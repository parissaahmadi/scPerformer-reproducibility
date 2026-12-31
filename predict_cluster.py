"""Predict cluster IDs for new rows with exactly the original feature ordering.
Only load locally-generated/trusted joblib artifacts.
"""
import argparse
from pathlib import Path
import numpy as np,joblib
from label_free_experiment import build
ap=argparse.ArgumentParser()
ap.add_argument('--artifacts',type=Path,required=True)
ap.add_argument('--matrix',type=Path,required=True,help='2-D numpy .npy cells by features; same feature order')
ap.add_argument('--output',type=Path,required=True)
a=ap.parse_args()
if a.output.exists(): ap.error('output already exists')
obj=joblib.load(a.artifacts/'preprocessing.joblib')
X=np.load(a.matrix,allow_pickle=False)
if X.ndim!=2 or X.shape[1]!=obj['pca'].n_features_in_: ap.error('wrong feature count or shape')
Z=obj['scaler'].transform(obj['pca'].transform(X)).astype('float32')
model,enc=build(Z.shape[1]);model.load_weights(str(a.artifacts/'autoencoder.weights.h5'))
E=enc.predict(Z,verbose=0)
p=obj['attention_kmeans'].predict(E)
np.savetxt(a.output,p,fmt='%d',delimiter=',',header='cluster_id',comments='')
print('Wrote',len(p),'cluster IDs')

