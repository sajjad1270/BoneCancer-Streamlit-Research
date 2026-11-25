"""Public-facing, image-free Streamlit interface for the audited research engine.

No training, no bundled Kaggle X-rays, no archived XAI image assets.
Local validation and rights review are required before any public deployment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import engine as E

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "pro_assets"
CSV_METRICS = ASSETS / "final_9_experiment_comparison.csv"
CSV_COST = ASSETS / "federated_cost_summary.csv"
SETTINGS = ("centralized", "iid", "noniid")

st.set_page_config(
    page_title="Bone Cancer Research | Federated X-ray Classification",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)


def verify_public_package() -> None:
    """Check the image-free package structure, not the original 139-file audit."""
    if E.ROOT.resolve() != ROOT:
        raise RuntimeError("The research engine points to an unexpected project root.")
    hashes = E.BASELINE.get("hashes", {})
    if len(hashes) != 16 or E.BASELINE.get("samples"):
        raise RuntimeError("Expected 16 audited source/model/config files and no demo samples.")
    if sum(path.startswith("models/") and path.endswith(".pth") for path in hashes) != 9:
        raise RuntimeError("The nine frozen checkpoint records are incomplete.")
    for path in (CSV_METRICS, CSV_COST):
        if not path.is_file():
            raise RuntimeError(f"Missing research metrics: {path.name}")


try:
    verify_public_package()
except Exception as exc:
    st.error(f"Cloud package verification failed: {exc}")
    st.stop()

st.title("Bone X-ray Classification Research Dashboard")
st.warning(
    "Research prototype only — not a medical diagnostic device. "
    "Cancer scores are uncalibrated model outputs, NOT clinical cancer risk. "
    "Grad-CAM heatmaps are NOT verified tumour boundaries."
)

with st.sidebar:
    st.subheader("Research workspaces")
    page = st.radio(
        "Navigate",
        ("X-ray analysis", "Research performance", "Methodology & limitations"),
        key="public_page",
    )
    st.caption("Five simulated FL clients · frozen weights · CPU inference")
    st.caption("No built-in Kaggle images · no model training")


def show_analysis() -> None:
    st.subheader("X-ray analysis")
    st.info(
        "Upload only an image you are authorized to use and that contains no "
        "patient identifiers. The image is sent to the app server for processing. "
        "This public demonstration has no clinical-data security certification."
    )

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        uploaded = st.file_uploader(
            "Upload an authorized JPEG or PNG (maximum 20 MiB)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            max_upload_size=20,
            key="public_uploaded_image",
        )
        consent = st.checkbox(
            "I confirm that I have permission to use this de-identified image.",
            value=False,
            key="public_consent",
        )
        image_bytes = uploaded.getvalue() if uploaded is not None else None
        if image_bytes is not None:
            try:
                preview = E.decode_image(image_bytes)
                st.image(preview, caption="Input preview", width=340)
            except Exception as exc:
                st.error(f"Invalid image: {exc}")
                image_bytes = None

    with right:
        mode = st.radio(
            "Comparison mode",
            ("Single training setting", "Compare all three settings"),
            key="public_mode",
        )
        if mode == "Single training setting":
            setting = st.selectbox(
                "Training setting", SETTINGS,
                format_func=lambda s: E.SETTINGS[s][0],
                key="public_setting",
            )
            chosen_settings = (setting,)
        else:
            chosen_settings = SETTINGS
            st.caption("Runs all nine checkpoints sequentially; this may be slow on cloud CPUs.")

        st.write("**Frozen ensemble weights (MobileNet / DenseNet / EfficientNet)**")
        for setting in chosen_settings:
            weights = E.SETTINGS[setting][2]
            st.caption(f"{E.SETTINGS[setting][0]}: " + " / ".join(f"{w:.2f}" for w in weights))
        st.caption("Threshold = 0.50 · Cancer class index = 1 · CPU only")
        run = st.button(
            "Run analysis", type="primary",
            disabled=image_bytes is None or not consent,
            key="public_run",
        )

    key = (
        hashlib.sha256(image_bytes).hexdigest() if image_bytes is not None else None,
        tuple(chosen_settings),
    )
    if st.session_state.get("public_result", {}).get("key") != key:
        st.session_state.pop("public_result", None)

    if run and image_bytes is not None:
        progress = st.progress(0, text="Checking frozen models...")
        collected = {}
        try:
            for i, setting in enumerate(chosen_settings):
                def on_progress(j: int, model_name: str, *, index=i, code=setting) -> None:
                    fraction = (index * 3 + min(j, 3)) / (len(chosen_settings) * 3)
                    progress.progress(fraction, text=f"{E.SETTINGS[code][0]} · {model_name}")

                collected[setting] = E.run(
                    image_bytes, setting, device_choice="cpu", progress=on_progress
                )
            st.session_state["public_result"] = {"key": key, "results": collected}
        except Exception as exc:
            st.session_state.pop("public_result", None)
            st.error(f"Analysis stopped; no partial result was retained: {exc}")
        finally:
            progress.empty()

    saved = st.session_state.get("public_result")
    if saved is None:
        st.caption("Select an image, confirm permission and run analysis to see results.")
        return

    results = saved["results"]
    st.divider()
    st.subheader("Classification results")
    columns = st.columns(len(results))
    for column, (setting, result) in zip(columns, results.items()):
        with column:
            st.markdown(f"**{E.SETTINGS[setting][0]}**")
            st.metric("Predicted image label", E.CLASSES[result["predicted"]])
            st.metric("Cancer model score", f"{result['p']:.4%}")
            st.caption("Uncalibrated classification score, not a clinical risk estimate")

    focus = st.selectbox(
        "Detailed training setting", tuple(results),
        format_func=lambda s: E.SETTINGS[s][0],
        key="public_focus",
    )
    r = results[focus]
    rows = [
        {
            "CNN": E.NAMES[m],
            "Cancer score": r["models"][m]["p"],
            "Predicted label": E.CLASSES[r["models"][m]["predicted"]],
            "Frozen weight": r["weights"][i],
        }
        for i, m in enumerate(E.ORDER)
    ]
    st.markdown("**Individual CNN predictions**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    target = st.radio("Grad-CAM target class", ("Cancer", "Non-Cancer"), horizontal=True)
    target_idx = 1 if target == "Cancer" else 0
    view_options = ("Weighted composite",) + tuple(E.NAMES[m] for m in E.ORDER)
    view = st.selectbox("Explanation", view_options, key="public_cam_view")
    if view == "Weighted composite":
        cam = r["maps"][target_idx]
    else:
        model_key = next(m for m in E.ORDER if E.NAMES[m] == view)
        cam = r["models"][model_key]["maps"][target_idx]

    a, b, c = st.columns(3)
    with a:
        st.image(r["image"], caption="Model input · 224 × 224", use_container_width=True)
    with b:
        st.image(E.heat_rgb(cam), caption=f"{target} heatmap", use_container_width=True)
    with c:
        st.image(E.overlay(r["image"], cam), caption="Grad-CAM overlay", use_container_width=True)
    st.caption(
        "7 × 7 native feature maps interpolated to 224 × 224. "
        "Composite = weighted sum of separately normalized CNN maps. "
        "This is not a tumour segmentation or the exact gradient of ensemble probability."
    )

    export = {
        "research_only": True,
        "clinical_use": False,
        "scores_calibrated": False,
        "threshold": 0.5,
        "setting_results": {
            setting: {
                "label": E.CLASSES[result["predicted"]],
                "cancer_score": result["p"],
                "weights": dict(zip(E.ORDER, result["weights"])),
                "individual_scores": {m: result["models"][m]["p"] for m in E.ORDER},
            }
            for setting, result in results.items()
        },
    }
    st.download_button(
        "Download numeric research results (JSON; no X-ray included)",
        data=json.dumps(export, indent=2),
        file_name="research_scores.json",
        mime="application/json",
        key="public_numeric_export",
    )
    if st.button("Clear analysis from this session", key="public_clear"):
        st.session_state.pop("public_result", None)
        st.rerun()


def show_performance() -> None:
    st.subheader("Archived held-out test performance")
    st.caption(
        "Historical experimental results on the original 1,884-image held-out test set. "
        "No test radiographs are included in or loaded by this public application."
    )
    df = pd.read_csv(CSV_METRICS)
    if len(df) != 9 or not {"Setting", "Model", "F1", "Accuracy", "ROC_AUC"}.issubset(df.columns):
        st.error("Archived metrics CSV has an unexpected structure.")
        return
    possible = ("F1", "Accuracy", "ROC_AUC", "Precision", "Recall", "Specificity")
    metric = st.selectbox("Compare metric", tuple(col for col in possible if col in df.columns))
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    st.bar_chart(df, x="Model", y=metric, color="Setting", stack=False)
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.subheader("Federated resource estimates")
    st.dataframe(pd.read_csv(CSV_COST), hide_index=True, use_container_width=True)
    st.caption("Communication volumes are analytical estimates, not measured hospital-network traffic.")


def show_methodology() -> None:
    st.subheader("Methodology and limitations")
    st.write(
        "Three ImageNet-pretrained CNNs were trained under centralized, five-client "
        "FedAvg-IID and five-client FedAvg-NonIID (Dirichlet α = 0.5) settings. "
        "Best checkpoints and ensemble weights were selected using validation F1, "
        "then frozen before held-out test evaluation."
    )
    st.table(pd.DataFrame([
        {
            "Setting": E.SETTINGS[s][0],
            "MobileNetV3-L": E.SETTINGS[s][2][0],
            "DenseNet121": E.SETTINGS[s][2][1],
            "EfficientNet-B4": E.SETTINGS[s][2][2],
        }
        for s in SETTINGS
    ]))
    st.write(
        "Uploads use the verified 224 × 224 RGB/ImageNet preprocessing. "
        "Frozen CNN checkpoints are loaded sequentially on CPU. "
        "Both Cancer and Non-Cancer class-specific Grad-CAM maps are calculated."
    )
    st.warning(
        "This was a single-machine simulated federation, not a clinical deployment. "
        "No differential privacy, secure aggregation, patient-independent external "
        "validation, score calibration or verified tumour localization was established."
    )
    st.caption(
        "The image-free public package retains 16 audited checkpoint, configuration "
        "and source files. It does not include original Kaggle images or archived XAI maps."
    )


if page == "X-ray analysis":
    show_analysis()
elif page == "Research performance":
    show_performance()
else:
    show_methodology()
