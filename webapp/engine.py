"""Read-only local inference, reusing the verified research implementation."""
from __future__ import annotations
import gc
import hashlib
import io
import json
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads(Path(__file__).with_name('audit_baseline.json').read_text(encoding='utf-8'))
ORDER = ('mobilenet', 'densenet', 'efficientnet')
NAMES = dict(zip(ORDER, ('MobileNetV3-Large','DenseNet121','EfficientNet-B4')))
SETTINGS = {'centralized': ('Centralized','centralized',(0.25,0.5,0.25)),
            'iid': ('FedAvg-IID','federated/iid',(0.5,0.5,0.0)),
            'noniid': ('FedAvg-NonIID','federated/noniid',(0.25,0.5,0.25))}
STEMS = dict(zip(ORDER, ('mobilenet_v3','densenet121','efficientnet_b4')))
LAYERS = dict(zip(ORDER, ('features.16','features.denseblock4','features.8')))
SHAPES = dict(zip(ORDER, ((1,960,7,7),(1,1024,7,7),(1,1792,7,7))))
CLASSES = {0:'Non-Cancer',1:'Cancer'}
ATOL = 1e-4
LOCK = threading.Lock()
MAX_BYTES = 20 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(rel):
    path = ROOT / rel
    expected = BASELINE['hashes'][rel]
    require(sha(path) == expected, f'Audited file changed or mismatched: {rel}')
    return path


def decode_image(data):
    require(0 < len(data) <= MAX_BYTES, 'Image must be at most 20 MiB.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as im:
            require(im.format in ('JPEG','PNG'), 'Only JPEG and PNG images are supported.')
            require(im.width * im.height <= 25_000_000, 'Image exceeds 25 megapixels.')
            require(getattr(im,'n_frames',1) == 1, 'Animated or multi-frame images are unsupported.')
            # Match the original dataset: no EXIF auto-rotation, no crop or enhancement.
            return im.convert('RGB')


def fuse(maps, weights):
    arr = np.asarray(maps,dtype=np.float64)
    w = np.asarray(weights,dtype=np.float64)
    require(arr.shape==(3,224,224) and np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1, 'Invalid CAM stack')
    require(w.shape==(3,) and np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<1e-12,'Invalid weights')
    return np.clip(np.tensordot(w,arr,axes=(0,0)),0,1).astype(np.float32)


def weighted_probability(probs, weights):
    p,w = np.asarray(probs,dtype=np.float64),np.asarray(weights,dtype=np.float64)
    require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),'Invalid probabilities')
    require(w.shape==(3,) and np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<1e-12,'Invalid weights')
    return float(np.dot(w,p))


def overlay(image, cam):
    from matplotlib import colormaps
    heat = colormaps['inferno'](cam)[...,:3]
    alpha = .5 * cam[...,None]
    return np.rint(np.clip((1-alpha)*image/255.0+alpha*heat,0,1)*255).astype(np.uint8)


def heat_rgb(cam):
    from matplotlib import colormaps
    return np.rint(colormaps['inferno'](cam)[...,:3]*255).astype(np.uint8)


def checked_config(setting):
    _,folder,weights = SETTINGS[setting]
    rel = f'results/ensemble/{folder}/selected_ensemble_config.json'
    cfg = json.loads(verify(rel).read_text(encoding='utf-8-sig'))
    require(cfg['frozen_for_test_evaluation'] is True and cfg['selection_data_split']=='validation_only' and cfg['selected_ensemble_method']=='weighted_soft_voting','Invalid frozen config')
    require(cfg['model_order']==list(ORDER) and cfg['class_mapping']=={'0':'Non-Cancer','1':'Cancer'} and cfg['probability_class_index']==1, 'Class/model mapping changed')
    require(cfg['weighted_soft_voting']['weight_order']==list(ORDER) and tuple(cfg['weighted_soft_voting']['weights'][k] for k in ORDER)==weights,'Weight mismatch')
    require(cfg['thresholds']['individual_models']==cfg['thresholds']['weighted_soft_voting']==.5,'Threshold mismatch')
    paths = {}
    for k in ORDER:
        pname = 'MobileNetV3' if setting=='centralized' and k=='mobilenet' else NAMES[k]
        info = cfg['checkpoint_provenance'][pname]
        if setting=='centralized':
            file=STEMS[k]+'_best.pth'
            require(info['filename']==file,'Checkpoint name mismatch')
            rel='models/'+file
        else:
            rel=f'models/federated/{setting}/{STEMS[k]}_fedavg_{setting}_full_best.pth'
            require(info['checkpoint'].replace('\\','/')==rel,'Checkpoint path mismatch')
        require(info['sha256']==BASELINE['hashes'][rel],'Checkpoint provenance mismatch')
        paths[k]=(rel,info)
    return cfg,paths


def run(data, setting, device_choice='auto', progress=None):
    # Verify source bytes before import. No model cache, no upload written to disk.
    for rel in ('src/models.py','src/preprocessing.py','src/xai/__init__.py','src/xai/gradcam.py'):
        verify(rel)
    sys.path.insert(0,str(ROOT/'src')) if str(ROOT/'src') not in sys.path else None
    import torch
    from models import create_mobilenet_v3,create_densenet121,create_efficientnet_b4
    from preprocessing import val_transform
    from xai import GradCAM,get_target_layer
    factories = dict(zip(ORDER,(create_mobilenet_v3,create_densenet121,create_efficientnet_b4)))
    cfg,paths = checked_config(setting)
    weights = tuple(cfg['weighted_soft_voting']['weights'][k] for k in ORDER)
    require(device_choice in ('auto','cpu','cuda'),'Invalid device')
    require(device_choice!='cuda' or torch.cuda.is_available(),'CUDA is unavailable')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_choice=='auto' else device_choice)
    im=decode_image(data)
    tensor=val_transform(im).unsqueeze(0)
    image=np.array(val_transform.transforms[0](im),dtype=np.uint8)
    require(tuple(tensor.shape)==(1,3,224,224) and image.shape==(224,224,3),'Preprocessing mismatch')
    results={}
    with LOCK:
        torch.set_num_threads(2)
        for j,k in enumerate(ORDER):
            if progress: progress(j,NAMES[k])
            rel,info=paths[k]
            path=verify(rel)
            model=checkpoint=engine=layer=None
            try:
                checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                model=factories[k](num_classes=2,pretrained=False)
                model.load_state_dict(checkpoint['model_state_dict'],strict=True)
                checkpoint=None
                model.eval().requires_grad_(False).to(device)
                layer=get_target_layer(model,NAMES[k])
                require(dict(model.named_modules())[LAYERS[k]] is layer,'Target layer mismatch')
                count=len(layer._forward_hooks)
                engine=GradCAM(model,layer)
                with torch.no_grad():
                    p=float(torch.softmax(model(tensor.to(device)).float(),dim=1)[0,1].item())
                require(np.isfinite(p) and 0<=p<=1,'Invalid model probability')
                maps={}; constants={}; gradients={}
                for c in (0,1):
                    r=engine.generate(tensor,target_class=c)
                    cam=r['heatmap']
                    require(r['target_class']==c and tuple(r['activation_shape'])==SHAPES[k] and tuple(r['gradient_shape'])==SHAPES[k],'Target/shape mismatch')
                    require(cam.shape==(224,224) and np.isfinite(cam).all() and cam.min()>=0 and cam.max()<=1,'Invalid CAM')
                    require(abs(r['cancer_probability']-p)<=ATOL and r['predicted_class']==int(p>=.5),'Prediction consistency failure')
                    require(len(layer._forward_hooks)==count and all(q.grad is None for q in model.parameters()),'Hook or gradient leakage')
                    require(np.isfinite(r['gradient_norm']),'Invalid gradient norm')
                    maps[c]=cam.copy(); constants[c]=bool(r['constant_cam']); gradients[c]=float(r['gradient_norm'])
                results[k]={'p':p,'predicted':int(p>=.5),'maps':maps,'constants':constants,'gradients':gradients,'sha256':info['sha256'],'metadata_warning':bool(info.get('architecture_metadata_mismatch',False))}
                verify(rel)
            finally:
                engine=layer=model=checkpoint=None
                gc.collect()
                if device.type=='cuda': torch.cuda.empty_cache()
        if progress: progress(3,'Complete')
    p=weighted_probability([results[k]['p'] for k in ORDER],weights)
    maps={c:fuse([results[k]['maps'][c] for k in ORDER],weights) for c in (0,1)}
    return {'setting':setting,'device':str(device),'image':image,'original_size':im.size,'models':results,'weights':weights,'p':p,'predicted':int(p>=.5),'maps':maps}


def demo_data(sample):
    entry=BASELINE['samples'][sample]
    return verify('dataset/validation/images/'+entry['image_id']).read_bytes()
