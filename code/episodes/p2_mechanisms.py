"""Section 5.4: what predicts recapture. Moderators measured during the rupture, interacted with the target indicator.
mkt_growth = arc growth of the buyer's total imports of the product, episode years vs pre years.
diversion  = arc growth of the supplier's exports of the product to all destinations other than the buyer, same windows."""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings("ignore")
D="data/episodes/"
EP={"CHN_NOR":("CHN_NOR",[579],[156],2010,2016),"RUS_TUR":("RUS_TUR",[792],[643],2016,2017),
 "QAT_imports":("QAT_blockade",[682,784],[634],2017,2020),"SAU_TUR":("SAU_TUR",[792],[682],2020,2022),
 "CHN_AUS":("CHN_AUS",[36],[156],2020,2023),"JPN_KOR":("JPN_KOR",[392],[410],2019,2022),
 "DNK_KWT":("DNK_cartoons",[208],[414],2006,2006),"DNK_SAU":("DNK_cartoons",[208],[682],2006,2006)}
arc=lambda x1,x0: np.where((x1+x0)>0,2*(x1-x0)/(x1+x0),np.nan)
U=pd.read_csv(D+"units_rebuilt.csv.gz",dtype={"k":str,"p":str}); out=[]; cache={}
for e,(f,T,S,a,b) in EP.items():
    if f not in cache:
        x=pd.read_csv(D+"ep_%s.csv.gz"%f,dtype={"k":str}); x["v"]=pd.to_numeric(x.v,errors="coerce").fillna(0); cache[f]=x
    df=cache[f]; u=U[U.episode==e].copy(); ks=set(u.k)
    d=df[df.k.isin(ks)&(df.t.between(a-3,b))].copy(); d["p"]=np.where(d.i.isin(T),"TREATED",d.i.astype(str))
    w=lambda g,lo,hi: g[g.t.between(lo,hi)].v.sum()/(hi-lo+1)
    buy=d[d.j.isin(S)]; m=buy.groupby("k").apply(lambda g: arc(w(g,a,b),w(g,a-3,a-1))).rename("mkt_growth")
    oth=d[~d.j.isin(S)&d.p.isin(set(u.p))]
    dv=oth.groupby(["p","k"]).apply(lambda g: arc(w(g,a,b),w(g,a-3,a-1))).rename("diversion")
    u=u.merge(m.reset_index(),on="k",how="left").merge(dv.reset_index(),on=["p","k"],how="left"); out.append(u)
    print(e,"done",flush=True)
M=pd.concat(out,ignore_index=True); M["ek"]=M.episode+"_"+M.k
for c in ["mkt_growth","diversion"]: M[c]=M[c].astype(float); M["z_"+c]=(M[c]-M[c].mean())/M[c].std()
M=M.dropna(subset=["y_post","y_dur","z_mkt_growth","z_diversion"])
r=pf.feols("y_post ~ y_dur + y_dur:treated + treated + z_mkt_growth + z_mkt_growth:treated + z_diversion + z_diversion:treated | ek",data=M,vcov={"CRV1":"ek"})
print(r.tidy().round(4)); print("N",r._N,"sd y_post",round(M.y_post.std(),3))
r.tidy().to_csv(D+"mechanisms_rebuilt.csv")
