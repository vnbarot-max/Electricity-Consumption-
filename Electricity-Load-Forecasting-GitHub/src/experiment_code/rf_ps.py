import numpy as np, time, pickle
from common import *
from sklearn.ensemble import RandomForestRegressor
summ=None
lagidx=[1,2,24,25,48,72,168,169]
def feats(Xw):
    z=Xw[...,:168]; c=Xw[...,168:]
    lg=np.stack([z[...,168-l] for l in lagidx],-1)
    r=[z[...,-24:].mean(-1),z[...,-24:].std(-1),z.mean(-1),z.std(-1)]
    return np.concatenate([lg,np.stack(r,-1),c],-1)
Xtr,Ytr=windows(TS_TRAIN); Xva,Yva=windows(TS_VAL); Xfu,Yfu=windows(TS_TRAIN_FULL); Xte,_=windows(TS_TEST)
Ftr,Fva,Ffu,Fte=feats(Xtr),feats(Xva),feats(Xfu),feats(Xte)
cfgs=[dict(n_estimators=100,max_depth=8,min_samples_leaf=5),dict(n_estimators=100,max_depth=14,min_samples_leaf=2)]
P=np.zeros((N,len(TS_TEST),H)); t0=time.time(); tfit=0
for k in range(N):
    best=None
    for c in cfgs:
        m=RandomForestRegressor(max_features=0.5,n_jobs=1,random_state=0,**c).fit(Ftr[k],Ytr[k]); v=np.abs(m.predict(Fva[k])-Yva[k]).mean()
        if best is None or v<best[0]: best=(v,c)
    t1=time.time(); m=RandomForestRegressor(max_features=0.5,n_jobs=1,random_state=0,**best[1]).fit(Ffu[k],Yfu[k]); tfit+=time.time()-t1
    P[k]=m.predict(Fte[k])
    if k%40==0: print(k,time.time()-t0,flush=True)
pickle.dump((pred_to_kw(P),dict(train_min=tfit/60,lat_ms=0)),open('res_rfps.pkl','wb')); print('done',time.time()-t0)
