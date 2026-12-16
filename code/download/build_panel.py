"""Build HS6 monthly panel: reporter, partner, hs6, period -> value_eur, qty_100kg."""
import pandas as pd, glob, os, pyarrow as pa, pyarrow.parquet as pq
src=sorted(glob.glob('data/algeria/detail/*.csv.gz'))
out='data/algeria/hs6.parquet'; w=None; tot=0; cn8=0
for f in src:
    d=pd.read_csv(f,dtype={'product':str,'reporter':'category','partner':'category','period':str,'indicator':'category'})
    cn8+=int((d['product'].str.len()==8).sum())
    d=d[d['product'].str.len()==6]
    p=d.pivot_table(index=['reporter','partner','product','period'],columns='indicator',values='value',aggfunc='sum',observed=True).reset_index()
    p.columns.name=None
    p=p.rename(columns={'product':'hs6','VALUE_IN_EUROS':'value_eur','QUANTITY_IN_100KG':'qty_100kg'})
    for c in ['value_eur','qty_100kg']:
        if c not in p: p[c]=float('nan')
    p=p[['reporter','partner','hs6','period','value_eur','qty_100kg']].astype({'reporter':str,'partner':str})
    t=pa.Table.from_pandas(p,preserve_index=False)
    if w is None: w=pq.ParquetWriter(out,t.schema)
    w.write_table(t); tot+=len(p)
w.close(); print('HS6 rows',tot,'| CN8 rows skipped',cn8, '| size MB',round(os.path.getsize(out)/1e6,1))
