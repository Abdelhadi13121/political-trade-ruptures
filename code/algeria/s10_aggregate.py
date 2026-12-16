"""Stage 10-A/B: aggregate gravity benchmark (PPML, pair + exporter-month + destination-month FE)."""
import pandas as pd, numpy as np, pyfixest as pf, warnings, itertools
warnings.filterwarnings('ignore')
p=pd.read_parquet('data/algeria/hs6.parquet'); main=set(pd.read_csv('data/algeria/main_sample_hs6.csv',dtype=str).hs6)
EU3={'PT','FR','IT'}
p=p[~((p.reporter=='ES')&p.partner.isin(EU3))]
def phase(per):
    if per<='2022-02': return 'pre'
    if per<='2022-05': return 'anticip'
    if per=='2022-06': return 'trans1'
    if per<='2023-12': return 'freeze'
    if per<='2024-10': return 'partial'
    if per<='2024-12': return 'trans2'
    return 'post'
def agg(sub,name):
    a=sub.groupby(['reporter','partner','period'],as_index=False).value_eur.sum()
    idx=pd.MultiIndex.from_product([sorted(a.reporter.unique()),sorted(a.partner.unique()),sorted(a.period.unique())],names=['reporter','partner','period'])
    a=a.set_index(['reporter','partner','period']).reindex(idx,fill_value=0).reset_index()
    a['pair']=a.reporter+'_'+a.partner; a['it']=a.reporter+a.period; a['dt']=a.partner+a.period; a['ph']=a.period.map(phase)
    return a
PH=['anticip','trans1','freeze','partial','trans2','post']
def est(a,tp):
    d=a.copy()
    for k in PH: d['T_'+k]=((d.pair==tp)&(d.ph==k)).astype(int)
    m=pf.fepois('value_eur ~ '+'+'.join('T_'+k for k in PH)+' | pair + it + dt',d,vcov={'CRV1':'pair'})
    return m.coef(), m.se()
out=[]
for name,sub in [('main sample (955 products)',p[p.hs6.isin(main)]),('all products excl. ch.27',p[~p.hs6.str.startswith('27')])]:
    a=agg(sub,name); b,se=est(a,'ES_DZ')
    print(f'\n=== {name}: {len(a)} pair-months, {a.pair.nunique()} pairs')
    # permutation: every other pair as placebo-treated
    pl={}
    for tp in sorted(a.pair.unique()):
        if tp=='ES_DZ': continue
        try: pl[tp]=est(a,tp)[0]
        except Exception as e: pass
    pl=pd.DataFrame(pl).T
    for k in PH:
        c=b['T_'+k]; r=(pl['T_'+k].abs()>=abs(c)).mean(); 
        print(f'  {k:8s} coef {c:6.2f} (cluster se {se["T_"+k]:.2f})  => {100*(np.exp(c)-1):+5.0f}% | placebo |coef|: median {pl["T_"+k].abs().median():.2f}, max {pl["T_"+k].abs().max():.2f}; permutation p = {max(r,1/(len(pl)+1)):.3f} ({len(pl)} placebo pairs)')
        out.append((name,k,c,se['T_'+k],100*(np.exp(c)-1),r,len(pl)))
    if name.startswith('main'):
        # monthly event study, reference = Mar 2021-Feb 2022
        d=a.copy(); months=[m for m in sorted(d.period.unique()) if not ('2021-03'<=m<='2022-02')]
        for m_ in months: d['E_'+m_.replace('-','_')]=((d.pair=='ES_DZ')&(d.period==m_)).astype(int)
        m=pf.fepois('value_eur ~ '+'+'.join('E_'+x.replace('-','_') for x in months)+' | pair + it + dt',d,vcov={'CRV1':'pair'})
        es=pd.DataFrame({'period':months,'coef':m.coef().values,'se':m.se().values}); es.to_csv('output/algeria/event_study_aggregate.csv',index=False)
        pre=es[es.period<='2021-02']; print(f'  EVENT STUDY pre-period (2017-01..2021-02, ref Mar21-Feb22): mean coef {pre.coef.mean():.3f}, sd {pre.coef.std():.3f}, range [{pre.coef.min():.2f}, {pre.coef.max():.2f}]')
        for y in ['2017','2018','2019','2020']: print(f'    {y}: mean {es[es.period.str[:4]==y].coef.mean():+.3f}')
        print('    2022-03..05:',es[(es.period>='2022-03')&(es.period<='2022-05')].coef.round(2).tolist())
        print('    trough:',es.loc[es.coef.idxmin()].to_dict())
        for a_,b_ in [('2023-07','2023-12'),('2024-01','2024-10'),('2025-01','2025-06'),('2025-07','2025-12'),('2026-01','2026-09')]:
            print(f'    {a_}..{b_}: mean coef {es[(es.period>=a_)&(es.period<=b_)].coef.mean():+.2f}')
pd.DataFrame(out,columns=['sample','phase','coef','se','pct','perm_share','n_placebo']).to_csv('output/algeria/aggregate_gravity.csv',index=False)
