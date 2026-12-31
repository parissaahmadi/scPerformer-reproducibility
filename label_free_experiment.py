"""New label-free research protocol (2026), not a reproduction of the 2024 paper."""
from pathlib import Path
import argparse,json,time
import h5py,numpy as np,tensorflow as tf,joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,silhouette_score
from scipy.optimize import linear_sum_assignment
from positive_random_attention import PositiveRandomAttention
from tensorflow import keras
SEED=1992

def score(y,p):
    _,yi=np.unique(y,return_inverse=True); _,pi=np.unique(p,return_inverse=True)
    cm=np.zeros((yi.max()+1,pi.max()+1),dtype=int)
    np.add.at(cm,(yi,pi),1)
    a,b=linear_sum_assignment(-cm)
    return {'purity':float(cm.max(axis=0).sum()/cm.sum()),
            'hungarian_accuracy':float(cm[a,b].sum()/cm.sum()),
            'ari':float(adjusted_rand_score(y,p)),'nmi':float(normalized_mutual_info_score(y,p))}
def cluster(train,test):
    candidates=[]
    for k in (5,10,15,20):
        if k>=len(train): continue
        km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(train)
        if len(np.unique(km.labels_))<2: continue
        sil=silhouette_score(train,km.labels_,sample_size=min(1000,len(train)),random_state=SEED)
        candidates.append((float(sil),k,km))
    s,k,km=max(candidates,key=lambda x:x[0])
    return km.predict(test),km,{'selected_k':k,'train_silhouette':s,
       'candidate_scores':{str(x[1]):x[0] for x in candidates}}
def build(d):
    x=keras.Input((d,),name='pca_features')
    h=keras.layers.GaussianNoise(.15)(x)
    h=keras.layers.Reshape((d,1))(h)
    h=keras.layers.Dense(16)(h)
    # Fixed component identity, not gene sequence or positional biology.
    position=tf.constant(np.sin(np.arange(d)[:,None] / (1+np.arange(16)[None,:])).astype("float32"))
    h=h+position
    a=PositiveRandomAttention(16,4,nb_features=32,seed=SEED)(h,h,h)
    h=keras.layers.LayerNormalization()(h+a)
    h=keras.layers.Flatten()(h)
    z=keras.layers.Dense(12,name='embedding')(h)
    dec=keras.layers.Dense(64,activation='relu')(z)
    dec=keras.layers.Dense(d,name='reconstruction')(dec)
    model=keras.Model(x,dec); encoder=keras.Model(x,z)
    model.compile(optimizer=keras.optimizers.Adam(.001),loss='mse')
    return model,encoder
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path)
    ap.add_argument('--demo',action='store_true')
    ap.add_argument('--samples',type=int,default=1200)
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if bool(args.data)==args.demo: ap.error('choose exactly one of --data or --demo')
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(SEED); keras.utils.set_random_seed(SEED)
    t=time.monotonic()
    if args.demo:
        n=400; p=64
        y_demo=rng.integers(0,5,n)
        cent=rng.normal(0,2,(5,p))
        X=(cent[y_demo]+rng.normal(0,.8,(n,p))).astype('float32')
        ids=np.arange(n)
    else:
        with h5py.File(args.data,'r') as f:
            n=f['X'].shape[0]
            ids=np.sort(rng.choice(n,size=min(n,args.samples),replace=False))
            X=np.asarray(f['X'][ids,:],dtype='float32')
    order=rng.permutation(len(X)); cut=int(.8*len(order))
    tr,te=order[:cut],order[cut:]
    pca=PCA(n_components=min(32,len(tr)-1,X.shape[1]),random_state=SEED)
    scaler=StandardScaler()
    a=scaler.fit_transform(pca.fit_transform(X[tr])).astype('float32')
    b=scaler.transform(pca.transform(X[te])).astype('float32')
    # No cell labels accessible to training, preprocessing, k selection or embeddings.
    pb,pca_kmeans,mb=cluster(a,b)
    model,encoder=build(a.shape[1])
    hist=model.fit(a,a,epochs=args.epochs,batch_size=64,verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor='loss',patience=5,restore_best_weights=True)])
    embtr=encoder.predict(a,verbose=0); embte=encoder.predict(b,verbose=0)
    pe,ae_kmeans,me=cluster(embtr,embte)
    # Only at this point read biological labels for external evaluation.
    if args.demo: yt=y_demo[te]
    else:
        with h5py.File(args.data,'r') as f:
            yt=f['obs/cell_type_int'][ids][te]
    mb.update(score(yt,pb)); me.update(score(yt,pe))
    joblib.dump({'pca':pca,'scaler':scaler,'baseline_kmeans':pca_kmeans,'attention_kmeans':ae_kmeans},args.output/'preprocessing.joblib')
    model.save_weights(str(args.output/'autoencoder.weights.h5'))
    result={'scope':'synthetic demo' if args.demo else 'PBMC random subset, new label-free protocol; not publication result',
        'seed':SEED,'n_train':len(tr),'n_test':len(te),'pca_dimensions':a.shape[1],
        'train_epochs':len(hist.history['loss']),'final_train_mse':float(hist.history['loss'][-1]),
        'PCA_KMeans':mb,'attention_denoising_AE_KMeans':me,'seconds':round(time.monotonic()-t,2)}
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    # Verify artifact reload and identical predictions for a few held-out rows.
    restored,re=build(a.shape[1]);restored.load_weights(str(args.output/'autoencoder.weights.h5'))
    recovered=joblib.load(args.output/'preprocessing.joblib')
    np.testing.assert_allclose(re.predict(b[:5],verbose=0),embte[:5],rtol=1e-5,atol=1e-5)
    assert np.array_equal(recovered['attention_kmeans'].predict(embte[:5]),pe[:5])
    print('artifact reload and prediction: PASS')
if __name__=='__main__': main()


