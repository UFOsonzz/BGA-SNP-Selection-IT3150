"""FP32 CPU SDPA implementation of TabPFN-v2's attention operation.
No weights, features, samples or greedy candidates are changed. The upstream
v2.0.9 implementation enables PyTorch SDPA only on CUDA; this uses the same
operation on CPU. Reference implementation remains available for validation.
"""
import torch
from tabpfn.model.multi_head_attention import MultiHeadAttention
REFERENCE_ATTENTION=MultiHeadAttention.compute_attention_heads

def cpu_attention(q,k,v,kv,qkv,dropout_p=None,softmax_scale=None):
    assert (k is None)==(v is None)
    assert sum([qkv is None,kv is None,k is None and v is None])==2
    assert (qkv is None)!=(q is None)
    if qkv is not None:q,k,v=qkv.unbind(dim=-3)
    elif kv is not None:k,v=kv.unbind(dim=-3)
    share=q.shape[-2]//k.shape[-2]
    if share!=1:
        k=MultiHeadAttention.broadcast_kv_across_heads(k,share)
        v=MultiHeadAttention.broadcast_kv_across_heads(v,share)
    scale=float(torch.sqrt(torch.tensor(1.0/q.shape[-1]))) if softmax_scale is None else softmax_scale
    return torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=dropout_p or 0.,scale=scale).transpose(1,2)


# The upstream fingerprint loop restarts collision search at zero for every
# duplicate. Seen hashes only grow, so previously failed offsets remain invalid.
# Remembering the next offset for identical rows is exactly equivalent.
import numpy as np
from tabpfn.model.preprocessing import AddFingerprintFeaturesStep,float_hash_arr
REFERENCE_FINGERPRINT=AddFingerprintFeaturesStep._transform

def fast_fingerprint(self,X,*,is_test=False):
    hashes=np.zeros(X.shape[0],dtype=X.dtype);salted=X+self.rnd_salt_
    if is_test:
        memo={}
        for i,row in enumerate(salted):
            key=row.tobytes()
            if key not in memo:memo[key]=float_hash_arr(row+self.rnd_salt_)
            hashes[i]=memo[key]
    else:
        seen=set();offsets={}
        for i,row in enumerate(salted):
            key=row.tobytes();offset=offsets.get(key,0)
            h=float_hash_arr(row if offset==0 else row+offset)
            while h in seen:
                offset+=1;h=float_hash_arr(row+offset)
            offsets[key]=offset+1;seen.add(h);hashes[i]=h
    return np.concatenate([X,hashes.reshape(-1,1)],axis=1)

def enable():
    MultiHeadAttention.compute_attention_heads=staticmethod(cpu_attention)
    AddFingerprintFeaturesStep._transform=fast_fingerprint
    classifier_module.initialize_tabpfn_model=copied_initialization

def disable():
    MultiHeadAttention.compute_attention_heads=staticmethod(REFERENCE_ATTENTION)
    AddFingerprintFeaturesStep._transform=REFERENCE_FINGERPRINT
    classifier_module.initialize_tabpfn_model=REFERENCE_INITIALIZE

def predict_checked(model,X):
    """Reuse predictions for identical query rows; expand to every original row.
    Training rows are never removed. Recompute the original full query batch
    with upstream attention when the two top probabilities are very close.
    """
    unique,inverse=np.unique(X,axis=0,return_inverse=True)
    prob=model.predict_proba(unique)[inverse]
    top=np.partition(prob,-2,axis=1)[:,-2:]
    if np.any(top[:,1]-top[:,0]<5e-4):
        disable()
        try:prob=model.predict_proba(X)
        finally:enable()
    return model.classes_[prob.argmax(axis=1)]

# Cache pristine pretrained weights, but deepcopy before every fit. No fitted
# transformer state is shared between candidate panels.
import copy
from functools import lru_cache
import tabpfn.classifier as classifier_module
REFERENCE_INITIALIZE=classifier_module.initialize_tabpfn_model

@lru_cache(maxsize=4)
def pristine_initialization(**kwargs):
    return REFERENCE_INITIALIZE(**kwargs)

def copied_initialization(**kwargs):
    return copy.deepcopy(pristine_initialization(**kwargs))
