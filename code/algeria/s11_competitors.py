"""Stage 11-B/C/D: competitors' entrenchment, Spain's market share, import prices."""
import pandas as pd, numpy as np, warnings, statsmodels.formula.api as smf, pyfixest as pf
warnings.filterwarnings('ignore')
c=pd.read_parquet('data/algeria/cells.parquet')
# ---------- C. Spain's share of the eight exporters' shipments, by destination (products Spain supplied before: es_share_dp>0)
print('C. SPAIN SHARE of EU-8 exports, products with Spanish presence before (value-weighted), by destination',flush=True)
s=c[c.es_share_dp>0]; rows=[]
for d,x in s.groupby('partner'):
    r={'dest':d}
    for k in ['pre0','pre','frz','p25','p26']: r[k]=x[x.reporter=='ES']['v_'+k].sum()/x['v_'+k].sum()
    rows.append(r)
S=pd.DataFrame(rows).set_index('dest'); S['chg_p25']=S.p25-S.pre; S['chg_p26']=S.p26-S.pre; print((100*S).round(1).to_string(),flush=True)
o=S.drop(index='DZ'); print(f"  Algeria change 2026 vs before: {100*S.loc['DZ','chg_p26']:+.1f} pts; other destinations: mean {100*o.chg_p26.mean():+.1f}, sd {100*o.chg_p26.std():.1f}, min {100*o.chg_p26.min():+.1f} -> Algeria rank {int((S.chg_p26<=S.loc['DZ','chg_p26']).sum())} of {len(S)} from bottom",flush=True)
S.to_csv('output/algeria/spain_share_by_destination.csv')
# product-level share change, Algeria vs other destinations, by Spain's initial share
t=c[c.es_share_dp>0].groupby(['partner','hs6']).apply(lambda x: pd.Series({'sh_pre':x[x.reporter=='ES'].v_pre.sum()/x.v_pre.sum(),'sh_p26':(x[x.reporter=='ES'].v_p26.sum()/x.v_p26.sum()) if x.v_p26.sum()>0 else np.nan,'w':x.v_pre.sum()}),include_groups=False).reset_index().dropna()
t['d']=t.sh_p26-t.sh_pre; t['dz']=(t.partner=='DZ').astype(int); t['hs2']=t.hs6.str[:2]
m=pf.feols('d ~ dz + dz:sh_pre + sh_pre | hs6',t,vcov={'CRV1':'hs6'}); print('  product-level change in Spanish share (2026 minus before), product fixed effects:'); print(pd.DataFrame({'coef':m.coef(),'se':m.se(),'p':m.pvalue()}).round(3).to_string(),flush=True)
# ---------- B. competitors: growth of non-Spanish exporters' cells, Algeria vs other destinations
k=c[(c.reporter!='ES')&(c.incumbent==1)].copy()
def resid(d,y):
    r=pd.Series(np.nan,index=d.index)
    for h,x in d.groupby('hs2'):
        x=x[x[y].notna()]; fit=x[x.partner!='DZ']
        if len(fit)<30 or fit.reporter.nunique()<2: continue
        R=pd.get_dummies(x.reporter,dtype=float); X=R.values; mk=(x.partner!='DZ').values
        b=np.linalg.lstsq(X[mk],x[y].values[mk],rcond=None)[0]; r.loc[x.index]=x[y].values-X@b
    return r
for y in ['g_pre0','g_frz','g_p25','g_p26']: k['r_'+y]=resid(k,y)
k['dz']=(k.partner=='DZ').astype(int); k['dest_fe']=k.partner
print('\nB. COMPETITORS (7 other exporters, own regular products): growth residual on Algeria x Spain pre-share, destination fixed effects',flush=True)
for lab,kk in [('all 7',k),('France excluded',k[k.reporter!='FR'])]:
    for y in ['r_g_pre0','r_g_frz','r_g_p25','r_g_p26']:
        d=kk.dropna(subset=[y]); m=pf.feols(f'{y} ~ dz:es_share_dp + es_share_dp | partner',d,vcov={'CRV1':'hs6'})
        print(f"  [{lab}] {y:9s}: Algeria x Spain share = {m.coef()['dz:es_share_dp']:+.3f} (se {m.se()['dz:es_share_dp']:.3f}, p={m.pvalue()['dz:es_share_dp']:.3f}); Spain share elsewhere = {m.coef()['es_share_dp']:+.3f}; n={len(d):,}",flush=True)
# by bins of Spain's share
k['bin']=pd.cut(k.es_share_dp,[-.01,0,.1,.3,.6,1.0],labels=['0','0-10%','10-30%','30-60%','60-100%'])
tab=k.groupby(['bin','dz'],observed=True)[['r_g_frz','r_g_p25','r_g_p26']].mean().unstack('dz'); n=k.groupby(['bin','dz'],observed=True).size().unstack('dz')
print('  mean residual growth by Spain pre-share bin (0 = other destinations, 1 = Algeria):'); print(tab.round(2).to_string()); print(n.to_string(),flush=True)
k.to_parquet('data/algeria/cells_competitors.parquet')
# ---------- D. import prices: unit values of competitors' shipments
u=c[(c.reporter!='ES')&(c.incumbent==1)].copy()
for a in ['pre','frz','p25','p26']: u['uv_'+a]=np.where((u['q_'+a]>0)&(u['v_'+a]>0),u['v_'+a]/(u['q_'+a]*100),np.nan)
print('\nD. PRICES: change in log unit value of competitors shipments (vs before), Algeria x Spain pre-share; exporter-product and destination fixed effects, weighted by pre-freeze value',flush=True)
for a in ['frz','p25','p26']:
    u['dl']=np.log(u['uv_'+a]/u.uv_pre); d=u[np.isfinite(u.dl)&(u.dl.abs()<2)].copy(); d['dz']=(d.partner=='DZ').astype(int); d['ip']=d.reporter+d.hs6
    m=pf.feols('dl ~ dz:es_share_dp + es_share_dp | ip + partner',d,vcov={'CRV1':'hs6'},weights='v_pre')
    print(f"  {a}: Algeria x Spain share = {m.coef()['dz:es_share_dp']:+.3f} (se {m.se()['dz:es_share_dp']:.3f}, p={m.pvalue()['dz:es_share_dp']:.3f}); n={len(d):,}",flush=True)
    m=pf.feols('dl ~ dz | ip',d,vcov={'CRV1':'hs6'},weights='v_pre'); print(f"       Algeria average (exporter-product FE): {m.coef()['dz']:+.3f} (se {m.se()['dz']:.3f})",flush=True)
