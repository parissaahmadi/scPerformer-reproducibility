"""Independent research variant, not the published 2024 code.
Positive orthogonal random features inspired by Choromanski et al.,
https://arxiv.org/abs/2009.14794. No claim of exact official FAVOR+ implementation.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

def orthogonal_features(d, r, seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range((r+d-1)//d):
        q, R = np.linalg.qr(rng.normal(size=(d,d)))
        q = q * np.where(np.diag(R) < 0, -1., 1.)
        blocks.append(q.T)
    w = np.concatenate(blocks, axis=0)[:r]
    radii = np.linalg.norm(rng.normal(size=(r,d)), axis=1)
    return (w*radii[:,None]).T.astype(np.float32)

def log_features(x, w):
    x = x * tf.pow(tf.cast(tf.shape(x)[-1],x.dtype), -.25)
    return tf.matmul(x,w)-.5*tf.reduce_sum(tf.square(x),axis=-1,keepdims=True)

def positive_attention(q,k,v,w,key_mask=None,causal=False):
    ql=log_features(q,w)
    kl=log_features(k,w)
    qp=tf.exp(ql-tf.reduce_max(ql,axis=-1,keepdims=True))
    if key_mask is None:
        key_mask=tf.ones([tf.shape(k)[0],tf.shape(k)[2]],tf.bool)
    key_mask=tf.cast(key_mask,tf.bool)[:,None,:,None]
    key_mask=tf.broadcast_to(key_mask,tf.concat([tf.shape(kl)[:-1],[1]],axis=0))
    floor=tf.cast(-1e30,kl.dtype)
    if not causal:
        safe=tf.where(key_mask,kl,floor)
        scale=tf.reduce_max(safe,axis=[2,3],keepdims=True)
        kp=tf.where(key_mask,tf.exp(safe-scale),tf.zeros_like(kl))
        kv=tf.einsum('bhlr,bhld->bhrd',kp,v)
        ks=tf.reduce_sum(kp,axis=2)
        numerator=tf.einsum('bhlr,bhrd->bhld',qp,kv)
        denominator=tf.einsum('bhlr,bhr->bhl',qp,ks)
        return tf.math.divide_no_nan(numerator,denominator[...,None])
    tf.debugging.assert_equal(tf.shape(q)[2],tf.shape(k)[2])
    # Prefix scan with running maximum keeps future keys out of normalization.
    kt=tf.transpose(kl,[2,0,1,3])
    vt=tf.transpose(v,[2,0,1,3])
    mt=tf.transpose(key_mask,[2,0,1,3])
    max0=tf.fill(tf.concat([tf.shape(kl)[:2],[1]],0),floor)
    sum0=tf.zeros(tf.concat([tf.shape(kl)[:2],tf.shape(kl)[-1:]],0),kl.dtype)
    kv0=tf.zeros(tf.concat([tf.shape(kl)[:2],tf.shape(kl)[-1:],tf.shape(v)[-1:]],0),kl.dtype)
    def step(state, elems):
        old, ks, kv=state
        logits, val, valid=elems
        safe=tf.where(valid,logits,floor)
        new=tf.maximum(old,tf.reduce_max(safe,axis=-1,keepdims=True))
        decay=tf.exp(old-new)
        kp=tf.where(valid,tf.exp(safe-new),tf.zeros_like(logits))
        return new,ks*decay+kp,kv*decay[...,None]+kp[...,None]*val[...,None,:]
    _, ks, kv=tf.scan(step,(kt,vt,mt),initializer=(max0,sum0,kv0))
    qt=tf.transpose(qp,[2,0,1,3])
    num=tf.einsum('lbhr,lbhrd->lbhd',qt,kv)
    den=tf.einsum('lbhr,lbhr->lbh',qt,ks)
    return tf.transpose(tf.math.divide_no_nan(num,den[...,None]),[1,2,0,3])

class PositiveRandomAttention(layers.Layer):
    def __init__(self,model_size,num_heads,nb_features=32,seed=None,causal=False,**kwargs):
        super().__init__(**kwargs)
        if model_size%num_heads: raise ValueError('model size must divide into heads')
        self.model_size=model_size; self.num_heads=num_heads; self.d=model_size//num_heads
        self.r=nb_features; self.seed=seed if seed is not None else int(np.random.randint(0,2**31-1))
        self.causal=causal
        self.WQ=layers.Dense(model_size); self.WK=layers.Dense(model_size)
        self.WV=layers.Dense(model_size); self.dense=layers.Dense(model_size)
        self.projection=self.add_weight(name='orthogonal_projection',shape=(self.d,self.r),
            initializer=tf.constant_initializer(orthogonal_features(self.d,self.r,self.seed)),trainable=False)
    def split(self,x):
        return tf.transpose(tf.reshape(x,[tf.shape(x)[0],tf.shape(x)[1],self.num_heads,self.d]),[0,2,1,3])
    def call(self,query,key,value,key_mask=None):
        y=positive_attention(self.split(self.WQ(query)),self.split(self.WK(key)),
                self.split(self.WV(value)),self.projection,key_mask,self.causal)
        y=tf.reshape(tf.transpose(y,[0,2,1,3]),[tf.shape(query)[0],tf.shape(query)[1],self.model_size])
        return self.dense(y)
    def get_config(self):
        return dict(super().get_config(),model_size=self.model_size,num_heads=self.num_heads,
                    nb_features=self.r,seed=self.seed,causal=self.causal)

