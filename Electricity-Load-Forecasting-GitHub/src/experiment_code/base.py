import numpy as np, time, pickle
from common import *
res={}
# seasonal naive
P=np.stack([np.stack([X[k,t-168:t-168+H] for t in TS_TEST]) for k in range(N)]); res['Seasonal naive']=P
Xte,_=windows(TS_TEST)             # [321,365,173]
Xtr,Ytr=windows(TS_TRAIN); Xva,Yva=windows(TS_VAL); Xfu,Yfu=windows(TS_FULL:=TS_TRAIN_FULL)
print(Xtr.shape,Xva.shape,Xfu.shape,Xte.shape,flush=True)
def fit(A,B,alpha):   # ridge w/ intercept, closed form
    A1=np.hstack([A,np.ones((len(A),1),np.float32)]).astype(np.float64)
    R=alpha*np.eye(A1.shape[1]); R[-1,-1]=0
    return np.linalg.solve(A1.T@A1+R, A1.T@B.astype(np.float64))
def pr(A,Wt): return np.hstack([A,np.ones((len(A),1),np.float32)])@Wt
alphas=[1e-4,1e-2,1,10,100,1000,1e4]
# ---- pooled
A=Xtr.reshape(-1,Xtr.shape[-1]); B=Ytr.reshape(-1,H); Av=Xva.reshape(-1,Xva.shape[-1]); Bv=Yva.reshape(-1,H)
va={a:np.abs(pr(Av,fit(A,B,a))-Bv).mean() for a in alphas}; print('pooled ridge val',va,flush=True)
a_best=min(va,key=va.get)
Af=Xfu.reshape(-1,Xfu.shape[-1]); Bf=Yfu.reshape(-1,H)
res['OLS pooled']=pred_to_kw(pr(Xte.reshape(-1,Xte.shape[-1]),fit(Af,Bf,1e-6)).reshape(N,-1,H))
res['Ridge pooled']=pred_to_kw(pr(Xte.reshape(-1,Xte.shape[-1]),fit(Af,Bf,a_best)).reshape(N,-1,H)); print('pooled alpha',a_best)
# ---- per-series
po=np.zeros((N,len(TS_TEST),H)); pr_=np.zeros_like(po); sel=[]
for k in range(N):
    v={a:np.abs(pr(Xva[k],fit(Xtr[k],Ytr[k],a))-Yva[k]).mean() for a in alphas}; ab=min(v,key=v.get); sel.append(ab)
    po[k]=pr(Xte[k],fit(Xfu[k],Yfu[k],1e-6)); pr_[k]=pr(Xte[k],fit(Xfu[k],Yfu[k],ab))
res['OLS per-series']=pred_to_kw(po); res['Ridge per-series']=pred_to_kw(pr_)
pickle.dump(res,open('res_base.pkl','wb'))
for n,P in res.items():
    m=metrics(P); print(n,{k:round(float(v),3) for k,v in m.items() if k!='ps_mae'},flush=True)
