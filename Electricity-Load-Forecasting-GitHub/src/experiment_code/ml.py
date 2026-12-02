import numpy as np, time, pickle, sys
from common import *
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
rng=np.random.RandomState(0)
lagidx=[1,2,24,25,48,72,168,169]
summ=np.stack([np.log(X[:,:NTR].mean(1)+1),X[:,:NTR].std(1)/(X[:,:NTR].mean(1)+1e-9)],1).astype(np.float32)
def feats(Xw):   # Xw [n_series,n_win,173]
    z=Xw[...,:168]; c=Xw[...,168:]
    lg=np.stack([z[...,168-l] for l in lagidx],-1)
    r=[z[...,-24:].mean(-1),z[...,-24:].std(-1),z.mean(-1),z.std(-1)]
    s=np.broadcast_to(summ[:,None,:],(Xw.shape[0],Xw.shape[1],2))
    return np.concatenate([lg,np.stack(r,-1),c,s],-1)
Xtr,Ytr=windows(TS_TRAIN); Xva,Yva=windows(TS_VAL); Xfu,Yfu=windows(TS_TRAIN_FULL); Xte,_=windows(TS_TEST)
F=lambda a:feats(a).reshape(-1,feats(a).shape[-1])
Ftr,Fva,Ffu,Fte=F(Xtr),F(Xva),F(Xfu),F(Xte)
Btr,Bva,Bfu=Ytr.reshape(-1,H),Yva.reshape(-1,H),Yfu.reshape(-1,H)
print('feat',Ftr.shape,flush=True)
res={}; log={}
def back(p): return pred_to_kw(p.reshape(N,-1,H))
def mae_kw(p,Xs): pass
# ---------- Random forest (reduced size)
cfgs=[dict(n_estimators=100,max_depth=18,min_samples_leaf=3)]  # depth 12 config already scored worse on validation (0.300 vs 0.288)
sub=lambda n,k: rng.choice(n,k,replace=False)
t0=time.time(); best=None
for c in cfgs:
    i=sub(len(Ftr),40000)
    m=RandomForestRegressor(max_features=0.5,n_jobs=1,random_state=0,**c).fit(Ftr[i],Btr[i]); v=np.abs(m.predict(Fva)-Bva).mean(); print('RF',c,v,flush=True)
    if best is None or v<best[0]: best=(v,c)
c=best[1]; i=sub(len(Ffu),50000)
t1=time.time(); m=RandomForestRegressor(max_features=0.5,n_jobs=1,random_state=0,**c).fit(Ffu[i],Bfu[i]); tt=time.time()-t1
t1=time.time(); p=m.predict(Fte); lat=(time.time()-t1)/len(Fte)*1000*0+ (time.time()-t1)/ (N*len(TS_TEST)) *1000
res['Random forest pooled']=back(p); log['Random forest pooled']=dict(train_min=tt/60,lat_ms=lat,cfg=c,params=None); print('RF done',time.time()-t0,flush=True)
# ---------- Gradient boosting (histogram GB, one model per horizon step)
cfgs=[dict(max_depth=4,learning_rate=0.1,max_iter=120),dict(max_depth=6,learning_rate=0.1,max_iter=120),dict(max_depth=6,learning_rate=0.05,max_iter=200)]
best=None; t0=time.time()
i=sub(len(Ftr),60000)
for c in cfgs:
    ms=[HistGradientBoostingRegressor(random_state=0,**c).fit(Ftr[i],Btr[i,h]) for h in range(0,24,6)]  # tune on 4 representative steps
    v=np.mean([np.abs(ms[j].predict(Fva)-Bva[:,6*j]).mean() for j in range(4)]); print('HGB',c,v,flush=True)
    if best is None or v<best[0]: best=(v,c)
c=best[1]; i=sub(len(Ffu),120000); t1=time.time()
ms=[HistGradientBoostingRegressor(random_state=0,**c).fit(Ffu[i],Bfu[i,h]) for h in range(24)]; tt=time.time()-t1
t1=time.time(); p=np.stack([m.predict(Fte) for m in ms],1); lat=(time.time()-t1)/(N*len(TS_TEST))*1000
res['Gradient boosting pooled']=back(p); log['Gradient boosting pooled']=dict(train_min=tt/60,lat_ms=lat,cfg=c); print('HGB done',time.time()-t0,flush=True)
pickle.dump((res,log),open('res_ml.pkl','wb'))
# ---------- MLP (sklearn, squared loss, adam, early stopping)
Atr=Xtr.reshape(-1,173); Av=Xva.reshape(-1,173); Af=Xfu.reshape(-1,173); At=Xte.reshape(-1,173)
best=None
for c in [dict(hidden_layer_sizes=(256,256),alpha=1e-4),dict(hidden_layer_sizes=(128,128),alpha=1e-3)]:
    i=sub(len(Atr),60000)
    m=MLPRegressor(max_iter=25,early_stopping=True,random_state=0,batch_size=512,**c).fit(Atr[i],Btr[i]); v=np.abs(m.predict(Av)-Bva).mean(); print('MLP',c,v,flush=True)
    if best is None or v<best[0]: best=(v,c)
c=best[1]; i=sub(len(Af),100000); t1=time.time()
m=MLPRegressor(max_iter=25,early_stopping=True,random_state=0,batch_size=512,**c).fit(Af[i],Bfu[i]); tt=time.time()-t1
t1=time.time(); p=m.predict(At); lat=(time.time()-t1)/(N*len(TS_TEST))*1000
npar=sum(w.size for w in m.coefs_)+sum(b.size for b in m.intercepts_)
res['MLP pooled']=back(p); log['MLP pooled']=dict(train_min=tt/60,lat_ms=lat,cfg=c,params=int(npar)); print('MLP done',flush=True)
pickle.dump((res,log),open('res_ml.pkl','wb'))
