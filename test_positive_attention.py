import numpy as np,tensorflow as tf,json
from positive_random_attention import orthogonal_features,positive_attention,log_features
rng=np.random.default_rng(2026)
w=tf.constant(orthogonal_features(8,32,42))
q=tf.constant(rng.normal(size=(2,2,5,8)).astype('float32'))
k=tf.constant(rng.normal(size=(2,2,5,8)).astype('float32'))
v=tf.constant(rng.normal(size=(2,2,5,3)).astype('float32'))
mask=tf.constant([[False,True,True,False,True],[False,False,False,False,False]])
# Explicit random-feature matrix is a test oracle only.
a=tf.exp(log_features(q,w)); b=tf.exp(log_features(k,w))
weights=tf.einsum('bhlr,bhmr->bhlm',a,b)
results={}
for causal in [False,True]:
    weights_mask=weights*tf.cast(mask[:,None,None,:],tf.float32)
    if causal: weights_mask*=tf.linalg.band_part(tf.ones((5,5)), -1, 0)
    expected=tf.math.divide_no_nan(tf.einsum('bhlm,bhmd->bhld',weights_mask,v),
                                    tf.reduce_sum(weights_mask,axis=-1,keepdims=True))
    with tf.GradientTape() as tape:
        tape.watch([q,k,v]); actual=positive_attention(q,k,v,w,mask,causal)
        loss=tf.reduce_sum(tf.square(actual))
    grads=tape.gradient(loss,[q,k,v])
    err=float(tf.reduce_max(tf.abs(expected-actual)))
    assert err<1e-5,err
    assert np.all(actual[1].numpy()==0)
    assert all(g is not None and np.isfinite(g.numpy()).all() for g in grads)
    results['causal' if causal else 'noncausal']={'max_abs_error':err,'all_masked_zero':True,'finite_gradients':True}
changed=tf.concat([k[:,:,:3],k[:,:,3:]*100.],axis=2)
before=positive_attention(q,k,v,w,mask,True)
after=positive_attention(q,changed,v,w,mask,True)
assert np.allclose(before[:,:,:3],after[:,:,:3],atol=1e-6)
assert np.isfinite(after.numpy()).all()
results['causal_future_invariance']=True
assert np.count_nonzero(w.numpy())==256
results['projection_nonzero']=True
q_long=tf.tile(q[:1,:,:1],[1,1,2000,1])
v_long=tf.tile(v[:1,:,:1],[1,1,2000,1])
y=positive_attention(q_long,q_long,v_long,w,causal=False)
assert y.shape==(1,2,2000,3) and np.isfinite(y.numpy()).all()
results['noncausal_length_2000']=True
print(json.dumps(results,indent=2))
from pathlib import Path
Path(__file__).with_name('positive_attention_test_report.json').write_text(json.dumps(results,indent=2))

