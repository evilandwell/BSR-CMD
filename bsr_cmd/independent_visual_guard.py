"""BVG reference folds and frozen DINOv2 feature extraction."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from .common import align_rows, normalize
from .visual_evidence import load_evidence_image


@dataclass(frozen=True)
class VisualGuardConfig:
    neighbors_per_fold: int = 15
    radius_neighbors: int = 120
    minimum_votes: int = 5
    minimum_support: float = .8
    pairwise_probability: float = .99

    def validate(self):
        for key in ('neighbors_per_fold','radius_neighbors','minimum_votes'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('minimum_support','pairwise_probability'):
            value=getattr(self,key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not .5<value<=1:
                raise ValueError(f'{key} must be finite in (0.5,1]')
        if self.minimum_votes>self.neighbors_per_fold:
            raise ValueError('minimum_votes exceeds neighbors_per_fold')
        return self


def reference_folds(ids,names,categories,reviewed):
    n=len(ids)
    if len(names)!=n or np.asarray(reviewed).shape!=(n,) or len(set(map(str,ids)))!=n:
        raise ValueError('invalid reference identities')
    class_ids=np.array([categories.index(c) if c in categories else -1 for c in names],dtype=int)
    folds=np.full(n,-1,dtype=int)
    for category in range(len(categories)):
        group=np.flatnonzero((class_ids==category)&~np.asarray(reviewed,dtype=bool))
        group=sorted(group,key=lambda i:hashlib.sha256(str(ids[i]).encode()).digest())
        for j,i in enumerate(group):folds[i]=j%2
    return class_ids,folds


def extract_features(model_dir,entries,ids,proposed,out,device,batch_size,signature):
    """Fixed standard DINOv2 CLS features. No remote code, head or fine-tuning."""
    cache=out/'dino_features.npz'
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if json.loads(str(z['metadata'].item()))['signature']!=signature:raise ValueError('DINO cache identity differs')
            order=align_rows(z['sample_ids'],ids)
            return z['image'][order].copy(),z['flipped'].copy(),z['flip_ids'].copy()
    import torch
    from transformers import AutoImageProcessor,AutoModel
    from PIL import ImageOps
    processor=AutoImageProcessor.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False,use_fast=False)
    model=AutoModel.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False).to(device).eval()
    if model.config.model_type!='dinov2':raise ValueError('requires the frozen standard DINOv2 encoder')
    for parameter in model.parameters():parameter.requires_grad_(False)
    def encode(indices,flip):
        values=[]
        with torch.inference_mode():
            for start in tqdm(range(0,len(indices),batch_size),desc='DINOv2镜像证据编码' if flip else 'DINOv2冻结图像编码',unit='批',dynamic_ncols=True):
                images=[load_evidence_image(entries[i]['path'])[0] for i in indices[start:start+batch_size]]
                if flip:images=[ImageOps.mirror(im) for im in images]
                inputs=processor(images=images,return_tensors='pt').to(device)
                value=model(**inputs).last_hidden_state[:,0].float().cpu().numpy()
                if not np.isfinite(value).all():raise FloatingPointError('nonfinite DINO feature')
                values.append(value)
        return normalize(np.concatenate(values)) if values else np.empty((0,model.config.hidden_size),dtype=np.float32)
    image=encode(list(range(len(ids))),False)
    selected=np.flatnonzero(proposed).tolist();flipped=encode(selected,True);flip_ids=np.asarray([str(ids[i]) for i in selected])
    temporary=cache.with_name('.'+cache.name+'.pending')
    try:
        with temporary.open('wb') as stream:np.savez_compressed(stream,image=image,flipped=flipped,sample_ids=ids,flip_ids=flip_ids,metadata=np.asarray(json.dumps(dict(signature=signature,model_type='dinov2',head='none',trained=False))))
        os.replace(temporary,cache)
    finally:
        if temporary.exists():temporary.unlink()
    model = None
    if device.startswith('cuda'):torch.cuda.empty_cache()
    return image,flipped,flip_ids
