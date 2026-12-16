"""Stage 11-A: Spain's own products. Product-level triple-difference residuals with fair selection, permutation inference, causal forest."""
import pandas as pd, numpy as np, warnings, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
c=pd.read_parquet('data/algeria/cells.parquet'); c=c[c.incumbent==1].copy(); c['pair']=c.reporter+'_'+c.partner
OUT=['g_pre0','g_frz','g_p25','g_p26']
def resid(d,y,tp):
    """additive exporter x chapter + destination x chapter effects, fitted WITHOUT the pseudo-treated pair; returns residual for every cell"""
    r=pd.Series(np.nan,index=d.index)
    for h,x in d.groupby('hs2'):
        x=x[x[y].notna()]; fit=x[x.pair!=tp]
        if len(fit)<30: continue
        R=pd.get_dummies(x.reporter,dtype=float); P=pd.get_dummies(x.partner,dtype=float).iloc[:,1:]; X=np.c_[R.values,P.values]
        m=(x.pair!=tp).values; b=np.linalg.lstsq(X[m],x[y].values[m],rcond=None)[0]; r.loc[x.index]=x[y].values-X@b
    return r
pairs=sorted(c.pair.unique()); res={}
for y in OUT:
    c['r_'+y]=resid(c,y,'ES_DZ'); t=c[c.pair=='ES_DZ']['r_'+y].dropna()
    pl=[]
    for tp in pairs:
        if tp=='ES_DZ': continue
        n=(c.pair==tp).sum()
        if n<100: continue
        rr=resid(c,y,tp); pl.append((tp,rr[c.pair==tp].mean(),rr[c.pair==tp].median(),n))
    pl=pd.DataFrame(pl,columns=['pair','mean','median','n'])
    pm=(pl['mean'].abs()>=abs(t.mean())).mean()
    print(f"{y:7s} Spain-Algeria: mean {t.mean():+.3f} (se {t.std()/np.sqrt(len(t)):.3f}), median {t.median():+.3f}, n={len(t)} | placebo pairs ({len(pl)}): mean of means {pl['mean'].mean():+.3f}, sd {pl['mean'].std():.3f}, min {pl['mean'].min():+.3f} | permutation p = {max(pm,1/(len(pl)+1)):.3f}",flush=True)
    res[y]=pl
t=c[c.pair=='ES_DZ']
print('\nDistribution of product-level effects, Spain-Algeria (DHS growth residual; -2 = disappeared, 0 = as expected):')
print(t[['r_g_frz','r_g_p25','r_g_p26']].describe(percentiles=[.1,.25,.5,.75,.9]).round(2).to_string())
print('products with exports = 0 in 2026:',int((t.v_p26==0).sum()),'of',len(t),'| control cells with 0 in 2026: %.1f%%'%(100*(c[c.pair!='ES_DZ'].v_p26==0).mean()), '| treated %.1f%%'%(100*(t.v_p26==0).mean()))
c.to_parquet('data/algeria/cells_resid.parquet')
# ---------- heterogeneity: best linear projection by interaction regression, then causal forest
X=['own_share','hhi_dp','n_suppliers_dp','uv_disp_p','luv_p','lsize_cell','regularity','perishable','lsize_p']
d=c.dropna(subset=X+['r_g_p26','r_g_p25']).copy()
Z=(d[X]-d[X].mean())/d[X].std(); Z.columns=['z_'+x for x in X]; d=pd.concat([d,Z],axis=1)
for y in ['r_g_p25','r_g_p26']:
    f=y+' ~ '+'+'.join(Z.columns)+' + treated + '+'+'.join(f'treated:{z}' for z in Z.columns)
    m=smf.ols(f,d).fit(cov_type='cluster',cov_kwds={'groups':d.hs6})
    k=[i for i in m.params.index if i.startswith('treated')]
    print(f'\nBest linear projection, outcome {y} (per 1 sd of each characteristic; clustered by product; n={len(d):,}, treated={int(d.treated.sum())})')
    print(pd.DataFrame({'coef':m.params[k],'se':m.bse[k],'p':m.pvalues[k]}).round(3).to_string())
    jt=m.wald_test(np.eye(len(m.params))[[list(m.params.index).index(i) for i in k if ':' in i]],scalar=True); print(f'  joint test of all interactions: p = {float(jt.pvalue):.4f}')
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
for y in ['r_g_p26']:
    cf=CausalForestDML(model_y=RandomForestRegressor(200,min_samples_leaf=20,n_jobs=2,random_state=1),model_t=RandomForestClassifier(200,min_samples_leaf=20,n_jobs=2,random_state=1),discrete_treatment=True,n_estimators=1000,min_samples_leaf=10,max_samples=0.45,cv=5,random_state=1)
    cf.fit(d[y].values,d.treated.values,X=d[X].values,groups=d.hs6.values)
    tt=d.treated==1; te=cf.effect(d.loc[tt,X].values); lo,hi=cf.effect_interval(d.loc[tt,X].values,alpha=0.05)
    ate=cf.ate_inference(d.loc[tt,X].values)
    print(f'\nCAUSAL FOREST, outcome {y}: average effect on Spain-Algeria products {ate.mean_point:+.3f} (se {ate.stderr_mean:.3f}); product-level effects: p10 {np.quantile(te,.1):+.2f}, median {np.median(te):+.2f}, p90 {np.quantile(te,.9):+.2f}; share with CI excluding zero: {100*np.mean((lo>0)|(hi<0)):.0f}%')
    print('  feature importance:',dict(zip(X,cf.feature_importances_.round(3))))
    # calibration: do predicted-high and predicted-low groups differ in realised residuals?
    t2=d[tt].assign(te=te); t2['q']=pd.qcut(t2.te,4,labels=['Q1 (most negative)','Q2','Q3','Q4']); print(t2.groupby('q',observed=True).agg(pred=('te','mean'),realised=(y,'mean'),n=(y,'size')).round(3).to_string())
    t2[['hs6','te',y]+X].to_csv('output/algeria/forest_spain_p26.csv',index=False)
