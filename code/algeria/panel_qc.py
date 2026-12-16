import pandas as pd, numpy as np
p=pd.read_parquet('data/algeria/hs6.parquet'); p['t']=pd.PeriodIndex(p.period,freq='M')
print('rows',len(p),'| pairs',p.groupby(['reporter','partner']).ngroups,'| HS6 codes',p.hs6.nunique(),'| months',p.period.min(),'to',p.period.max())
print('share of rows with quantity:',round(p.qty_100kg.notna().mean(),3),'| with value:',round(p.value_eur.notna().mean(),3))
lm=p.groupby(['reporter','partner']).period.max().value_counts(); print('last month by pair:',lm.to_dict())
# reconciliation with chapter totals downloaded earlier
c=pd.read_csv('data/algeria/comext_monthly.csv',dtype={'product':str}); c=c[c['product']=='TOTAL']
h=p.groupby(['reporter','partner','period']).value_eur.sum().reset_index()
m=h.merge(c[['reporter','partner','period','value_eur']],on=['reporter','partner','period'],suffixes=('_hs6','_tot'))
m['cv']=m.value_eur_hs6/m.value_eur_tot
print('HS6 sum / reported total, by pair (median over months):')
print(m.groupby(['reporter','partner'])['cv'].median().round(3).to_string())
es=m[(m.reporter=='ES')&(m.partner=='DZ')].set_index('period')['cv']
print('ES->DZ coverage by year:',es.groupby(es.index.str[:4]).median().round(3).to_dict())
# main sample definition
e=p[(p.reporter=='ES')&(p.partner=='DZ')]
pre=e[(e.period>='2020-03')&(e.period<='2022-02')&(e.value_eur>0)].groupby('hs6').period.nunique()
main=pre[pre>=12].index; main=[x for x in main if not x.startswith('27')]
ev=e[e.hs6.isin(main)]
print(f'\nMAIN SAMPLE: {len(main)} HS6 products exported by Spain to Algeria in >=12 of the 24 months Mar 2020-Feb 2022 (ch.27 excluded)')
tot_pre=e[(e.period>='2021-03')&(e.period<='2022-02')].value_eur.sum(); main_pre=ev[(ev.period>='2021-03')&(ev.period<='2022-02')].value_eur.sum()
print(f'  they carry {100*main_pre/tot_pre:.0f}% of Spain->Algeria HS6 value in Mar 2021-Feb 2022 (ch.27 incl. in denominator)')
print('  chapters represented:',len({x[:2] for x in main}))
# how many have at least one competitor shipping the same product to Algeria pre-freeze
c=p[(p.partner=='DZ')&(p.reporter!='ES')&(p.period>='2021-03')&(p.period<='2022-02')&(p.value_eur>0)]
comp=c.groupby('hs6').reporter.nunique()
print('  with >=1 other EU exporter shipping to Algeria pre-freeze:',int(comp.reindex(main).fillna(0).ge(1).sum()))
d=p[(p.reporter=='ES')&(p.partner!='DZ')&(p.period>='2021-03')&(p.period<='2022-02')&(p.value_eur>0)].groupby('hs6').partner.nunique()
print('  with Spain exporting to >=3 comparison destinations pre-freeze:',int(d.reindex(main).fillna(0).ge(3).sum()))
pd.Series(main,name='hs6').to_csv('data/algeria/main_sample_hs6.csv',index=False)
