"""Table 6: robustness of the Spain-Algeria product-level estimates (same residual method as s11_spain.py)."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import importlib.util, sys
C=pd.read_parquet('data/algeria/cells.parquet'); C['pair']=C.reporter+'_'+C.partner
dhs=lambda a,b: np.where((a+b)>0,2*(b-a)/(a+b),np.nan)
def resid(d,y,tp):
    r=pd.Series(np.nan,index=d.index)
    for h,x in d.groupby('hs2'):
        x=x[x[y].notna()]; fit=x[x.pair!=tp]
        if len(fit)<30: continue
        R=pd.get_dummies(x.reporter,dtype=float); P=pd.get_dummies(x.partner,dtype=float).iloc[:,1:]; X=np.c_[R.values,P.values]
        m=(x.pair!=tp).values; b=np.linalg.lstsq(X[m],x[y].values[m],rcond=None)[0]; r.loc[x.index]=x[y].values-X@b
    return r
def effect(c,y,perm=False):
    r=resid(c,y,'ES_DZ'); t=r[c.pair=='ES_DZ'].dropna(); out=dict(mean=t.mean(),n=len(t))
    if perm:
        pl=[]
        for tp in sorted(c.pair.unique()):
            if tp=='ES_DZ' or (c.pair==tp).sum()<100: continue
            pl.append(resid(c,y,tp)[c.pair==tp].mean())
        pl=np.array(pl); out['p']=max((np.abs(pl)>=abs(t.mean())).mean(),1/(len(pl)+1)); out['n_plac']=len(pl)
    return out
W=['frz','p25','p26']; rows=[]
base=C[C.incumbent==1].copy()
for w in W: base['g_'+w]=dhs(base.v_pre,base['v_'+w]); base['gq_'+w]=dhs(base.q_pre,base['q_'+w]); base['g0_'+w]=dhs(base.v_pre0,base['v_'+w])
def row(lab,c,ys,perm=False):
    e=[effect(c,y,perm) for y in ys]; rows.append(dict(spec=lab,**{f'{w}':e[i]['mean'] for i,w in enumerate(W)},**({f'p_{w}':e[i]['p'] for i,w in enumerate(W)} if perm else {}),N=e[0]['n']))
    print(rows[-1],flush=True)
row('Baseline',base,['g_'+w for w in W])
row('Quantities',base,['gq_'+w for w in W],perm=True)
row('Pre-pandemic baseline',base,['g0_'+w for w in W])
c75=C[C.regularity>=0.75].copy()
for w in W: c75['g_'+w]=dhs(c75.v_pre,c75['v_'+w])
row('Regular = 75% of months',c75,['g_'+w for w in W])
for ex in sorted(set(base.reporter)-{'ES'}): row('drop exporter '+ex,base[base.reporter!=ex],['g_'+w for w in W])
for de in sorted(set(base.partner)-{'DZ'}): row('drop destination '+de,base[base.partner!=de],['g_'+w for w in W])
pd.DataFrame(rows).to_csv('output/algeria/table6_robustness.csv',index=False)
