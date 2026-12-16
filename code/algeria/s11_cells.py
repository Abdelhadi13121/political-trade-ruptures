"""Stage 11 data: one row per exporter-destination-product cell, window means, characteristics defined for every cell."""
import pandas as pd, numpy as np
p=pd.read_parquet('data/algeria/hs6.parquet'); p=p[~((p.reporter=='ES')&p.partner.isin(['PT','FR','IT']))&(~p.hs6.str.startswith('27'))]
W={'pre0':('2019-03','2020-02'),'pre':('2021-03','2022-02'),'frz':('2022-07','2023-12'),'p25':('2025-01','2025-12'),'p26':('2026-01','2026-09')}
key=['reporter','partner','hs6']; parts=[]
for k,(a,b) in W.items():
    n=len(pd.period_range(a,b,freq='M')); s=p[(p.period>=a)&(p.period<=b)].groupby(key)[['value_eur','qty_100kg']].sum()/n
    parts.append(s.rename(columns={'value_eur':'v_'+k,'qty_100kg':'q_'+k}))
c=pd.concat(parts,axis=1).fillna(0)
sel=p[(p.period>='2020-03')&(p.period<='2022-02')&(p.value_eur>0)].groupby(key).period.nunique()
c['regularity']=(sel/24).reindex(c.index).fillna(0); c['incumbent']=(c.regularity>=0.5).astype(int); c=c.reset_index()
dhs=lambda a,b: np.where((a+b)>0,2*(b-a)/(a+b),np.nan)
for k in ['frz','p25','p26']: c['g_'+k]=dhs(c.v_pre,c['v_'+k])
c['g_pre0']=dhs(c.v_pre0,c.v_pre)
# destination-product market structure before the freeze (EU8 suppliers)
g=c.groupby(['partner','hs6']); tot=g.v_pre.transform('sum')
c['own_share']=np.where(tot>0,c.v_pre/tot,0); c['hhi_dp']=g.own_share.transform(lambda s:(s**2).sum()) if False else (c.assign(s2=c.own_share**2).groupby(['partner','hs6']).s2.transform('sum'))
c['n_suppliers_dp']=c.assign(a=(c.v_pre>0)).groupby(['partner','hs6']).a.transform('sum')
es=c[c.reporter=='ES'].set_index(['partner','hs6']).own_share; c['es_share_dp']=pd.MultiIndex.from_frame(c[['partner','hs6']]).map(es).fillna(0).values
# product-level traits from all pairs
q=p[(p.period>='2021-03')&(p.period<='2022-02')&(p.value_eur>0)&(p.qty_100kg>0)].groupby(key)[['value_eur','qty_100kg']].sum().reset_index(); q['luv']=np.log(q.value_eur/(q.qty_100kg*100))
def tr(x):
    w=x.value_eur; mu=np.average(x.luv,weights=w); return pd.Series({'luv_p':mu,'uv_disp_p':np.sqrt(np.average((x.luv-mu)**2,weights=w)) if len(x)>=5 else np.nan,'lsize_p':np.log(w.sum()),'n_pairs_p':len(x)})
T=q.groupby('hs6').apply(tr,include_groups=False); c=c.join(T,on='hs6')
c['hs2']=c.hs6.str[:2]; ch=c.hs2.astype(int); c['perishable']=np.isin(ch,[1,2,3,4,6,7,8]).astype(int)
c['section']=pd.cut(ch,[0,5,14,15,24,27,38,40,43,49,63,67,71,83,85,89,92,99],labels=['animal','vegetable','fats','foodstuffs','mineral','chemicals','plastics','leather','wood_paper','textiles','footwear','stone_glass','metals','machinery','transport','instruments','misc']).astype(str)
c['lsize_cell']=np.log(c.v_pre.clip(lower=1)); c['treated']=((c.reporter=='ES')&(c.partner=='DZ')).astype(int)
c.to_parquet('data/algeria/cells.parquet'); print(c.shape, 'incumbent cells',int(c.incumbent.sum()),'treated incumbent',int((c.incumbent&c.treated).sum()))
print(c[c.incumbent==1][['g_frz','g_p25','g_p26','own_share','hhi_dp','n_suppliers_dp','es_share_dp','luv_p','uv_disp_p','regularity']].describe().T[['count','mean','50%']].round(2).to_string())
