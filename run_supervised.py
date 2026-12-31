# Private diagnostic: historical architecture + leakage-controlled small supervised pilot.
# NOT the paper's full benchmark or a corrected Performer/clustering implementation.
from pathlib import Path
import importlib.util,json,time,argparse
import numpy as np
import h5py
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score,adjusted_rand_score,normalized_mutual_info_score,confusion_matrix
from scipy.optimize import linear_sum_assignment
SEED=1992
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
ap=argparse.ArgumentParser(description="Historical and independent corrected supervised diagnostics, not exact 2024 reproduction")
ap.add_argument('--data',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--variant',choices=['historical','corrected'],default='historical')
ap.add_argument('--samples',type=int,default=1200)
ap.add_argument('--epochs',type=int,default=50)
args=ap.parse_args()
if args.output.exists(): ap.error('output exists')
source=Path(__file__).with_name(args.variant+'_performer.py')
data=args.data
out=args.output
t=time.monotonic()
with h5py.File(data,'r') as f:
    y=f['obs/cell_type_int'][:]
    classes,enc=np.unique(y,return_inverse=True)
    subset,_=train_test_split(np.arange(len(y)),train_size=args.samples,random_state=SEED,stratify=enc) if args.samples<len(y) else (np.arange(len(y)),None)
    subset=np.sort(subset)
    X=np.asarray(f['X'][subset,:],dtype=np.float32)
    y=enc[subset]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
pca=PCA(n_components=len(classes)-1,random_state=SEED)
train=pca.fit_transform(X_train)
test=pca.transform(X_test)
# Fixed train-derived offset and clipping; different from notebook's test-derived vocabulary.
offset=int(np.floor(min(0,float(train.min()))))
tr=np.maximum(train-offset,0).astype('int32')
max_token=int(tr.max())
te_raw=(test-offset).astype('int32')
clip_fraction=float(np.mean((te_raw<0)|(te_raw>max_token)))
te=np.clip(te_raw,0,max_token).astype('int32')
vocab=max_token+1
spec=importlib.util.spec_from_file_location('historical_performer',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
inp=keras.layers.Input(shape=(len(classes)-1,),dtype='int32')
performer=m.Performer(num_layers=4,model_size=40,num_heads=5,dff_size=128,vocab_size=vocab,maxlen=len(classes)-1)
x=performer(inp)
x=keras.layers.SpatialDropout1D(.2)(x)
x=keras.layers.Conv1D(64,15,padding='same',kernel_initializer='glorot_normal',kernel_regularizer=keras.regularizers.l2(.001))(x)
x=keras.layers.Activation('relu')(x)
x=keras.layers.GlobalMaxPooling1D()(x)
pred=keras.layers.Dense(len(classes),'softmax',kernel_initializer='glorot_uniform',kernel_regularizer=keras.regularizers.l2(.01))(x)
model=keras.Model(inp,pred)
model.compile(optimizer=keras.optimizers.AdamW(.001),loss='categorical_crossentropy',metrics=['accuracy'])
history=model.fit(tr,keras.utils.to_categorical(y_train,len(classes)),batch_size=64,epochs=args.epochs,verbose=0,shuffle=True,callbacks=[keras.callbacks.EarlyStopping(monitor="loss",patience=5,restore_best_weights=True)])
prob=model.predict(te,batch_size=64,verbose=0)
yhat=prob.argmax(1)
cm=confusion_matrix(y_test,yhat,labels=np.arange(len(classes)))
a,b=linear_sum_assignment(-cm)
res={'status':'completed','scope':f'{len(tr)+len(te)} cells / up to {args.epochs} epochs / supervised diagnostic variant {args.variant}; not paper replication','seed':SEED,'n_train':len(tr),'n_test':len(te),'classes':int(len(classes)),'vocab':vocab,'test_token_clip_fraction':clip_fraction,'epochs_completed':len(history.history['loss']),'history':{k:list(map(float,v)) for k,v in history.history.items()},'test_label_accuracy':float(accuracy_score(y_test,yhat)),'test_purity':float(cm.max(axis=0).sum()/cm.sum()),'test_hungarian_accuracy':float(cm[a,b].sum()/cm.sum()),'ari':float(adjusted_rand_score(y_test,yhat)),'nmi':float(normalized_mutual_info_score(y_test,yhat)),'seconds':round(time.monotonic()-t,2),'attention_implementation':('original zero-projection source' if args.variant=='historical' else 'new positive orthogonal random features; not official FAVOR+ certification'),'public_metric':False}
print(json.dumps(res,indent=2))
out.write_text(json.dumps(res,indent=2),encoding='utf8')
