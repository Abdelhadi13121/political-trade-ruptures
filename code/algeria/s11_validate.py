"""Stage 11-E: honest checks. Out-of-sample predictability of product-level effects; product exit against placebo pairs."""
import pandas as pd, numpy as np, warnings
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, roc_auc_score
warnings.filterwarnings('ignore')
c=pd.read_parquet('data/algeria/cells_resid.parquet')
X=['own_share','hhi_dp','n_suppliers_dp','uv_disp_p','luv_p','lsize_cell','regularity','perishable','lsize_p']
c['exit26']=(c.v_p26==0).astype(int); c['exit25']=(c.v_p25==0).astype(int)
# exit rates: Spain-Algeria vs every other pair (own regular products)
e=c.groupby('pair').agg(n=('exit26','size'),exit25=('exit25','mean'),exit26=('exit26','mean'),frz0=('v_frz',lambda v:(v==0).mean())); e=e[e.n>=100]
t=e.loc['ES_DZ']; o=e.drop(index='ES_DZ')
for k in ['frz0','exit25','exit26']: print(f"{k}: Spain-Algeria {100*t[k]:.1f}% | other pairs median {100*o[k].median():.1f}%, p90 {100*o[k].quantile(.9):.1f}%, max {100*o[k].max():.1f}% | rank {int((o[k]>=t[k]).sum())+1} of {len(e)} from top")
print('Algeria as destination, other exporters exit26:',(100*e[e.index.str.endswith('_DZ')].exit26).round(1).to_dict())
print('Spain as exporter, other destinations exit26:',(100*e[e.index.str.startswith('ES_')].exit26).round(1).to_dict())
# out-of-sample predictability among the 950 treated products
d=c[(c.pair=='ES_DZ')].dropna(subset=X+['r_g_p25','r_g_p26']); kf=KFold(5,shuffle=True,random_state=1)
for y in ['r_g_frz','r_g_p25','r_g_p26']:
    r2=[]
    for s in range(5):
        pr=cross_val_predict(RandomForestRegressor(500,min_samples_leaf=10,random_state=s,n_jobs=2),d[X],d[y],cv=KFold(5,shuffle=True,random_state=s)); r2.append(r2_score(d[y],pr))
    print(f'out-of-sample R2, forest predicting {y} from pre-freeze characteristics: {np.mean(r2):+.3f} (range {min(r2):+.3f} to {max(r2):+.3f})')
for y in ['exit25','exit26']:
    a=[]
    for s in range(5):
        pr=cross_val_predict(RandomForestClassifier(500,min_samples_leaf=10,random_state=s,n_jobs=2),d[X],d[y],cv=KFold(5,shuffle=True,random_state=s),method='predict_proba')[:,1]; a.append(roc_auc_score(d[y],pr))
    print(f'out-of-sample AUC, forest predicting {y}: {np.mean(a):.3f}')
# same exercise on a placebo pair group for comparison (other exporters to Algeria)
p2=c[c.pair.str.endswith('_DZ')&(c.pair!='ES_DZ')].dropna(subset=X+['r_g_p26'])
pr=cross_val_predict(RandomForestClassifier(300,min_samples_leaf=10,random_state=1,n_jobs=2),p2[X],p2.exit26,cv=kf,method='predict_proba')[:,1]; print(f'benchmark AUC for exit26, other exporters to Algeria (n={len(p2)}): {roc_auc_score(p2.exit26,pr):.3f}')
rf=RandomForestClassifier(500,min_samples_leaf=10,random_state=1,n_jobs=2).fit(d[X],d.exit26); print('importance for exit26:',dict(zip(X,rf.feature_importances_.round(3))))
print(d.groupby(pd.qcut(d.regularity,4,duplicates='drop'),observed=True).agg(exit26=('exit26','mean'),r25=('r_g_p25','mean'),r26=('r_g_p26','mean'),n=('exit26','size')).round(3).to_string())
print(d.groupby(pd.qcut(d.lsize_cell,4),observed=True).agg(exit26=('exit26','mean'),r25=('r_g_p25','mean'),r26=('r_g_p26','mean'),n=('exit26','size')).round(3).to_string())
