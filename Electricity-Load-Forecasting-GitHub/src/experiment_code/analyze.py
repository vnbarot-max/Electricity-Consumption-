import numpy as np, pickle, json, time
from common import *
from scipy.stats import wilcoxon
rb=pickle.load(open('res_base.pkl','rb')); rm,lm=pickle.load(open('res_ml.pkl','rb')); rp,lp=pickle.load(open('res_rfps.pkl','rb'))
R={'Seasonal naive':rb['Seasonal naive'],'OLS (per-series)':rb['OLS per-series'],'OLS (pooled)':rb['OLS pooled'],
   'Ridge (per-series)':rb['Ridge per-series'],'Ridge (pooled)':rb['Ridge pooled'],
   'Random forest (per-series)':rp,'Random forest (pooled)':rm['Random forest pooled'],
   'Gradient boosting (pooled)':rm['Gradient boosting pooled'],'MLP (pooled)':rm['MLP pooled']}
M={k:metrics(v) for k,v in R.items()}
out={'metrics':{k:{a:float(b) for a,b in v.items() if a!='ps_mae'} for k,v in M.items()}}
ok=np.ones(N,bool); ok[dead]=False
out['band_median_mae']={k:[float(np.median(M[k]['ps_mae'][(bands==b)&ok])) for b in range(4)] for k in R}
out['band_n']=[int(((bands==b)&ok).sum()) for b in range(4)]
# significance vs seasonal naive
names=[k for k in R if k!='Seasonal naive']; base=M['Seasonal naive']['ps_mae']
rows=[];ps=[]
for k in names:
    a=M[k]['ps_mae'][ok]; b=base[ok]
    p=wilcoxon(a,b).pvalue; ps.append(p)
    rows.append(dict(model=k,med_delta=float(np.median((a-b)/b*100)),won=int((a<b).sum()),n=int(ok.sum()),p=float(p)))
order=np.argsort(ps); m=len(ps); adj=np.zeros(m); run=0
for r,i in enumerate(order):
    run=max(run,(m-r)*ps[i]); adj[i]=min(1,run)
for i,r in enumerate(rows): r['p_holm']=float(adj[i]); r['sig']=bool(adj[i]<0.05)
out['sig']=rows
# pairwise: best vs others; pooled vs per-series
def cmp(a,b):
    x=M[a]['ps_mae'][ok]; y=M[b]['ps_mae'][ok]
    return dict(a=a,b=b,med_delta=float(np.median((x-y)/y*100)),a_wins=int((x<y).sum()),p=float(wilcoxon(x,y).pvalue))
out['pairs']=[cmp('Ridge (pooled)','Ridge (per-series)'),cmp('Random forest (pooled)','Random forest (per-series)'),cmp('Gradient boosting (pooled)','Ridge (per-series)'),cmp('MLP (pooled)','Ridge (per-series)'),cmp('Gradient boosting (pooled)','Random forest (pooled)'),cmp('Ridge (pooled)','OLS (pooled)')]
# band-wise relative gain pooled vs per-series
def bandrel(a,b): return [float(np.median(((M[a]['ps_mae']-M[b]['ps_mae'])/M[b]['ps_mae']*100)[(bands==bb)&ok])) for bb in range(4)]
out['pool_gain_ridge_by_band']=bandrel('Ridge (pooled)','Ridge (per-series)'); out['pool_gain_rf_by_band']=bandrel('Random forest (pooled)','Random forest (per-series)')
# rel improvement vs naive by band (median per-series)
out['vs_naive_by_band']={k:[float(np.median(((M[k]['ps_mae']-base)/np.where(base==0,1,base)*100)[(bands==bb)&ok])) for bb in range(4)] for k in names}
# cost: time linear models
Xtr,Ytr=windows(TS_TRAIN_FULL); A=np.hstack([Xtr.reshape(-1,173),np.ones((N*Xtr.shape[1],1),np.float32)]).astype(np.float64); B=Ytr.reshape(-1,H).astype(np.float64)
t=time.time(); Wt=np.linalg.solve(A.T@A+100*np.eye(174),A.T@B); tp=time.time()-t
t=time.time()
for k in range(N):
    Ak=np.hstack([Xtr[k],np.ones((Xtr.shape[1],1),np.float32)]).astype(np.float64); np.linalg.solve(Ak.T@Ak+1*np.eye(174),Ak.T@Ytr[k].astype(np.float64))
tps=time.time()-t
Xte,_=windows(TS_TEST); Ate=np.hstack([Xte.reshape(-1,173),np.ones((N*365,1),np.float32)]); t=time.time(); _=Ate@Wt; lat=(time.time()-t)/(N*365)*1000
out['cost']={'Seasonal naive':dict(params=0,train_min=0.0,lat_ms=0.0),'Ridge (pooled)':dict(params=174*24,train_min=tp/60,lat_ms=lat),'Ridge (per-series)':dict(params=174*24*N,train_min=tps/60,lat_ms=lat),
 'OLS (pooled)':dict(params=174*24,train_min=tp/60,lat_ms=lat),'OLS (per-series)':dict(params=174*24*N,train_min=tps/60,lat_ms=lat)}
for k,v in lm.items(): out['cost'][k.replace(' pooled',' (pooled)')]=dict(params=v.get('params'),train_min=float(v['train_min']),lat_ms=float(v['lat_ms']),cfg=str(v.get('cfg')))
out['cost']['Random forest (per-series)']=dict(params=None,train_min=float(lp['train_min']),lat_ms=None)
json.dump(out,open('results.json','w'),indent=1)
print(json.dumps(out,indent=1)[:6000])
