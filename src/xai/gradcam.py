
"""
Native PyTorch Grad-CAM implementation.

Bone Cancer Research Project
Supports:
    MobileNetV3-Large
    DenseNet121
    EfficientNet-B4

No training or checkpoint modification.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from torch import nn


CLASS_MAPPING = {
    0: "Non-Cancer",
    1: "Cancer",
}

THRESHOLD = 0.50


def get_target_layer(
    model: nn.Module,
    architecture: str,
) -> nn.Module:

    key = "".join(
        c for c in architecture.lower()
        if c.isalnum()
    )

    if key in ("mobilenetv3", "mobilenetv3large"):
        return model.features[-1]

    if key == "densenet121":
        return model.features.denseblock4

    if key == "efficientnetb4":
        return model.features[-1]

    raise ValueError(
        f"Unsupported architecture: {architecture}"
    )


class GradCAM:

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
    ):

        self.model = model
        self.target_layer = target_layer

        if not isinstance(target_layer, nn.Module):
            raise TypeError(
                "Target layer must be an nn.Module."
            )

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> dict:

        # -------------------------------------------------
        # Validate execution conditions
        # -------------------------------------------------

        if self.model.training:
            raise RuntimeError(
                "Grad-CAM requires model.eval()."
            )

        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "Grad-CAM cannot run inside inference_mode."
            )

        if input_tensor.shape != (1, 3, 224, 224):
            raise ValueError(
                f"Invalid input shape: "
                f"{tuple(input_tensor.shape)}"
            )

        if target_class not in (None, 0, 1):
            raise ValueError(
                "Target class must be None, 0 or 1."
            )

        if not torch.isfinite(input_tensor).all():
            raise ValueError("Non-finite input tensor.")

        device = next(self.model.parameters()).device

        captured = []

        # -------------------------------------------------
        # Capture feature activations
        # -------------------------------------------------

        def forward_hook(module, inputs, output):

            if not torch.is_tensor(output):
                raise TypeError(
                    "Target layer output must be a tensor."
                )

            captured.append(output)

        handle = self.target_layer.register_forward_hook(
            forward_hook
        )

        try:

            with torch.enable_grad():

                # Input gradients keep the graph available
                # even when model parameters are frozen.
                x = (
                    input_tensor.detach()
                    .clone()
                    .to(device=device, dtype=torch.float32)
                    .requires_grad_(True)
                )

                logits = self.model(x)

                if logits.shape != (1, 2):
                    raise ValueError(
                        f"Unexpected logits: {logits.shape}"
                    )

                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite logits.")

                probabilities = torch.softmax(
                    logits.detach().float(),
                    dim=1
                )

                cancer_probability = float(
                    probabilities[0, 1].item()
                )

                predicted_class = int(
                    cancer_probability >= THRESHOLD
                )

                selected_class = (
                    predicted_class
                    if target_class is None
                    else target_class
                )

                if len(captured) != 1:
                    raise RuntimeError(
                        "Expected exactly one target "
                        "layer activation."
                    )

                activation = captured[0]

                if activation.ndim != 4:
                    raise ValueError(
                        "Expected 4D spatial activation."
                    )

                if not torch.isfinite(activation).all():
                    raise RuntimeError(
                        "Non-finite activation."
                    )

                if not activation.requires_grad:
                    raise RuntimeError(
                        "Target activation has no gradient graph."
                    )

                # Target pre-softmax class score
                score = logits[0, selected_class]

                # Gradient with respect to feature activations.
                # Does not accumulate parameter gradients.
                gradients = torch.autograd.grad(
                    outputs=score,
                    inputs=activation,
                    retain_graph=False,
                    create_graph=False,
                )[0]

            if gradients.shape != activation.shape:
                raise RuntimeError(
                    "Activation/gradient shape mismatch."
                )

            if not torch.isfinite(gradients).all():
                raise RuntimeError(
                    "Non-finite gradients."
                )

            # -------------------------------------------------
            # Grad-CAM calculation
            # -------------------------------------------------

            with torch.no_grad():

                activation = activation.detach().float()
                gradients = gradients.detach().float()

                channel_weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                raw_cam = torch.relu(
                    (channel_weights * activation).sum(
                        dim=1,
                        keepdim=True
                    )
                )

                resized_cam = F.interpolate(
                    raw_cam,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                )

                if not torch.isfinite(resized_cam).all():
                    raise RuntimeError(
                        "Non-finite Grad-CAM values."
                    )

                # Min-max normalization
                cam_min = resized_cam.min()
                cam_max = resized_cam.max()
                cam_range = cam_max - cam_min

                constant_cam = bool(
                    cam_range.item() == 0.0
                )

                if constant_cam:

                    normalized_cam = torch.zeros_like(
                        resized_cam
                    )

                else:

                    normalized_cam = (
                        resized_cam - cam_min
                    ) / cam_range

                return {
                    "heatmap": (
                        normalized_cam[0, 0].cpu().numpy()
                    ),

                    "raw_heatmap": (
                        raw_cam[0, 0].cpu().numpy()
                    ),

                    "probabilities": (
                        probabilities[0].cpu().numpy()
                    ),

                    "cancer_probability": cancer_probability,

                    "predicted_class": predicted_class,

                    "predicted_label": (
                        CLASS_MAPPING[predicted_class]
                    ),

                    "target_class": selected_class,

                    "target_label": (
                        CLASS_MAPPING[selected_class]
                    ),

                    "activation_shape": (
                        tuple(activation.shape)
                    ),

                    "gradient_shape": (
                        tuple(gradients.shape)
                    ),

                    "gradient_norm": float(
                        gradients.norm().item()
                    ),

                    "constant_cam": constant_cam,

                    "device": str(device),
                }

        finally:

            # Prevent hooks or computation graphs from
            # persisting across future predictions.
            handle.remove()
            captured.clear()
