import numpy as np, datetime
def load():
    S=[]
    for line in open('/mnt/user-data/uploads/electricity_hourly_dataset.tsf',encoding='utf-8',errors='ignore'):
        if line.startswith('T') and ':' in line:
            S.append(np.array(line.strip().split(':',2)[2].split(','),dtype=np.float64))
    return np.vstack(S)
X=load(); N,T=X.shape
NTR=17544; W=168; H=24; STRIDE=24
mu=X[:,:NTR].mean(1,keepdims=True); sd=X[:,:NTR].std(1,keepdims=True); sd[sd==0]=1
Z=((X-mu)/sd).astype(np.float32)
d0=datetime.date(2012,1,1)
def cal(t):  # calendar features for forecast origin hour index t (start of target day)
    d=d0+datetime.timedelta(days=int(t//24)); dw=d.weekday(); m=d.month-1
    return [np.sin(2*np.pi*dw/7),np.cos(2*np.pi*dw/7),np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12),float(dw>=5)]
def origins(lo,hi):  # target block [t,t+24) fully inside [lo,hi)
    return np.arange(lo,hi-H+1,STRIDE) if lo>=W else np.arange(W,hi-H+1,STRIDE)
def windows(ts,i=None):
    ids=range(N) if i is None else [i]
    Xs=[];Ys=[]
    C=np.array([cal(t) for t in ts],dtype=np.float32)
    for k in ids:
        z=Z[k]
        Xin=np.stack([z[t-W:t] for t in ts]); Y=np.stack([z[t:t+H] for t in ts])
        Xs.append(np.hstack([Xin,C])); Ys.append(Y)
    return (np.stack(Xs),np.stack(Ys))  # [n_series,n_win,feat]
TS_TRAIN_FULL=origins(W,NTR)           # targets inside 2012-2013
VAL_START=NTR-8*7*24
TS_TRAIN=origins(W,VAL_START)          # train part (targets before validation block)
TS_VAL=origins(VAL_START,NTR)          # last 8 weeks
TS_TEST=np.arange(NTR,T-H+1,24)        # 365 daily origins in 2014
def to_kw(zp): return zp*sd[:,:,None]*1.0+mu[:,:,None] if zp.ndim==3 else zp
def truth_test():
    return np.stack([np.stack([X[k,t:t+H] for t in TS_TEST]) for k in range(N)])
Ytest=truth_test()   # [321,365,24] kW
bands=np.digitize(X.mean(1),[100,1000,10000])  # 0..3
dead=np.where((Ytest==0).all(axis=(1,2)))[0]
def metrics(P):
    err=P-Ytest
    mae=np.abs(err).mean(); rmse=np.sqrt((err**2).mean())
    ps_mae=np.abs(err).mean((1,2))
    ok=np.ones(N,bool); ok[dead]=False
    sst=((Ytest-Ytest.mean((1,2),keepdims=True))**2).sum((1,2)); sse=(err**2).sum((1,2))
    r2=1-sse[ok].sum()/sst[ok].sum()
    nz=(Ytest!=0).all(axis=(1,2)); 
    mape=np.mean([ (np.abs(err[k])/Ytest[k]).mean()*100 for k in np.where(nz)[0]])
    den=np.abs(Ytest)+np.abs(P); m=den>0
    smape=np.mean([ (200*np.abs(err[k])[m[k]]/den[k][m[k]]).sum()/m[k].size for k in np.where(ok)[0]])
    return dict(MAE=mae,RMSE=rmse,MAPE=mape,sMAPE=smape,R2=r2,ps_mae=ps_mae)
def pred_to_kw(zp):  # zp [321,365,24] standardized -> kW
    return zp*sd[:,:,None]+mu[:,:,None]
