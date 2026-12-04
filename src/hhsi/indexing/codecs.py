import json

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def pack4(values):
    v = (values.astype(np.int16)+8).astype(np.uint8)
    if v.shape[-1]%2:
        v = np.pad(v,[(0,0)]*(v.ndim-1)+[(0,1)])
    return v[...,::2] | (v[...,1::2]<<4)


def quantize(x,bits):
    limit = 127 if bits==8 else 7
    scale = np.maximum(np.abs(x).max(axis=1),1e-12)/limit
    values = np.clip(np.rint(x/scale[:,None]),-limit,limit).astype(np.int8)
    data = values if bits==8 else pack4(values)
    return data,scale.astype(np.float32),values*scale[:,None]


def packed_bits_dot(data,query,chunk=1024):
    even=np.ascontiguousarray(query[::2])
    odd=np.ascontiguousarray(query[1::2])
    bias=np.float32(8)*(even.sum()+odd.sum())
    result=np.empty(len(data),np.float32)
    work=np.empty((min(len(data),chunk),data.shape[1]),np.uint8)
    decoded=np.empty(work.shape,np.float32)
    for start in range(0,len(data),chunk):
        code=data[start:start+chunk]
        tmp=work[:len(code)]
        vec=decoded[:len(code)]
        np.bitwise_and(code,15,out=tmp)
        np.copyto(vec,tmp,casting="unsafe")
        scores=vec @ even
        np.right_shift(code,4,out=tmp)
        np.copyto(vec,tmp,casting="unsafe")
        scores+=vec[:,:len(odd)] @ odd
        result[start:start+len(code)]=scores-bias
    return result


def compress_metadata(a):
    a=dict(a)
    a["id_bytes"]=a.pop("passage_ids").astype("S")
    for key in ("entry_members","codec_row","coarse_members","source_topics"):
        if key in a and a[key].min(initial=0)>=0 and a[key].max(initial=0)<65536:
            a[key]=a[key].astype(np.uint16)
    for key in ("entity_json","topic_json"):
        if key not in a:
            continue
        table=json.loads(a.pop(key).tobytes())
        values=sorted(table)
        offsets=np.r_[0,np.cumsum([len(table[k]) for k in values])].astype(np.uint32)
        prefix=key[:-5]
        terms=[k.encode("utf-8") for k in values]
        a[prefix+"_bytes"]=np.frombuffer(b"".join(terms),dtype=np.uint8)
        a[prefix+"_term_offsets"]=np.r_[0,np.cumsum([len(k) for k in terms])].astype(np.uint32)
        a[prefix+"_offsets"]=offsets
        a[prefix+"_rows"]=np.array([i for k in values for i in table[k]],np.uint16)
    return a


def postings(a,prefix,lists=False):
    if prefix+"_offsets" not in a:
        return {}
    terms=a[prefix+"_bytes"].tobytes()
    bounds=a[prefix+"_term_offsets"]
    keys=[terms[i:j].decode() for i,j in zip(bounds,bounds[1:])]
    starts=a[prefix+"_offsets"]
    ids=a[prefix+"_rows"]
    return {k:(ids[i:j].tolist() if lists else ids[i:j]) for k,i,j in zip(keys,starts,starts[1:])}


def encode_passages(vectors, kind, labels=None):
    arrays = {}
    target = vectors
    if kind == "residual4":
        anchors = np.stack([vectors[labels == j].mean(axis=0) for j in range(int(labels.max()) + 1)])
        arrays.update(leaf_centers=anchors, leaf_topics=labels)
        target = vectors - anchors[labels]
    codes, scales, reconstruction = quantize(target, 8 if kind == "int8" else 4)
    if kind == "residual4":
        reconstruction = anchors[labels] + reconstruction
    else:
        reconstruction = np.zeros((1, vectors.shape[1]), np.float32)[np.zeros(len(vectors), np.int32)] + reconstruction
    arrays.update(leaf_codes=codes, leaf_scale=scales, leaf_norm=np.linalg.norm(reconstruction, axis=1))
    return arrays
