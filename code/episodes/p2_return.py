"""Return of vanished flows: dispute-hit vs ordinary exits (rebuilt 16 Dec 2026).
Units: buyer x HS6 product x supplier (targeted pair + buyer's 20 largest other suppliers in the pre-period),
products = HS6 lines the pair traded in >=2 of the 3 pre-episode years. Shares of the buyer's imports, BACI HS02 V202601.
Vanished: arc change of share, episode years vs 3 pre years, <= -1.9.
Outcomes: return_any (post share > 0 in arc terms > -1.9) and return_half (post share >= half the pre share)."""
import pandas as pd, numpy as np, itertools, pyfixest as pf, warnings; warnings.filterwarnings("ignore")
D="data/episodes/"
EP={"CHN_NOR":("CHN_NOR",[579],[156],2010,2016),"RUS_TUR":("RUS_TUR",[792],[643],2016,2017),
 "QAT_imports":("QAT_blockade",[682,784],[634],2017,2020),"SAU_TUR":("SAU_TUR",[792],[682],2020,2022),
 "CHN_AUS":("CHN_AUS",[36],[156],2020,2023),"JPN_KOR":("JPN_KOR",[392],[410],2019,2022),
 "DNK_KWT":("DNK_cartoons",[208],[414],2006,2006),"DNK_SAU":("DNK_cartoons",[208],[682],2006,2006)}
arc=lambda x1,x0: np.where((x1+x0)>0,2*(x1-x0)/(x1+x0),np.nan)
cache={}; allu=[]
for e,(f,T,S,a,b) in EP.items():
    if f not in cache:
        x=pd.read_csv(D+"ep_%s.csv.gz"%f,dtype={"k":str}); x["v"]=pd.to_numeric(x.v,errors="coerce").fillna(0); cache[f]=x
    df=cache[f]; last=int(df.t.max()); a2=min(b+3,last)
    imp=df[df.j.isin(S)].copy(); imp["p"]=np.where(imp.i.isin(T),"TREATED",imp.i.astype(str))
    pre=imp[(imp.p=="TREATED")&imp.t.between(a-3,a-1)&(imp.v>0)].groupby("k").t.nunique(); prods=pre[pre>=2].index
    imp=imp[imp.k.isin(prods)]
    pv=imp[imp.t.between(a-3,a-1)&(imp.p!="TREATED")].groupby("p").v.sum().sort_values(ascending=False)
    sup=["TREATED"]+list(pv.index[:20])
    tot=imp.groupby(["k","t"]).v.sum().rename("tot").reset_index()
    g=imp[imp.p.isin(sup)].groupby(["p","k","t"]).v.sum().reset_index().merge(tot,on=["k","t"]); g["s"]=g.v/g.tot
    w=lambda lo,hi: g[g.t.between(lo,hi)].groupby(["p","k"]).s.sum()/(hi-lo+1)
    u=pd.DataFrame({"s_drift":w(a-5,a-4),"s_pre":w(a-3,a-1),"s_dur":w(a,b),"s_post":w(b+1,a2)}).fillna(0).reset_index()
    u=u[u.s_pre>0]; u["y_dur"]=arc(u.s_dur,u.s_pre); u["y_post"]=arc(u.s_post,u.s_pre); u["pretrend"]=arc(u.s_pre,u.s_drift)
    u["treated"]=(u.p=="TREATED").astype(int); u["episode"]=e; u["post_years"]=a2-b
    allu.append(u); print(e,"units",len(u),"treated",int(u.treated.sum()),"post years",a2-b,flush=True)
A=pd.concat(allu,ignore_index=True); A.to_csv(D+"units_rebuilt.csv.gz",index=False)
V=A[A.y_dur<=-1.9].copy(); V["ek"]=V.episode+"_"+V.k
V["return_any"]=(V.y_post>-1.9).astype(int); V["return_half"]=(V.s_post>=0.5*V.s_pre).astype(int)
rows=[]
for e,gg in V.groupby("episode"):
    for y in ["return_any","return_half"]:
        r=pf.feols(f"{y} ~ treated | ek",data=gg,vcov={"CRV1":"ek"})
        rows.append(dict(episode=e,outcome=y,coef=r.coef().iloc[0],se=r.se().iloc[0],N=r._N,
            n_dispute=int(gg.treated.sum()),n_placebo=int((gg.treated==0).sum()),
            rate_dispute=gg.loc[gg.treated==1,y].mean(),rate_placebo=gg.loc[gg.treated==0,y].mean()))
R=pd.DataFrame(rows); R.to_csv(D+"return_by_episode_rebuilt.csv",index=False)
print(R.round(3).to_string())
# classifications
PRE={"QAT_imports":1,"RUS_TUR":1,"JPN_KOR":1,"CHN_AUS":1,"CHN_NOR":1,"SAU_TUR":0,"DNK_KWT":0,"DNK_SAU":0}   # recorded 27-28 Nov: state measure vs informal/consumer
POST={"QAT_imports":1,"RUS_TUR":1,"JPN_KOR":1,"CHN_AUS":1,"SAU_TUR":1,"CHN_NOR":0,"DNK_KWT":0,"DNK_SAU":0}  # defined after results (exploratory)
def perm(est,cls):
    k=list(est); e=np.array([est[x] for x in k]); g=np.array([cls[x] for x in k],bool)
    obs=e[g].mean()-e[~g].mean(); c=t=0
    for comb in itertools.combinations(range(len(k)),g.sum()):
        m=np.zeros(len(k),bool); m[list(comb)]=True; t+=1; c+=(e[m].mean()-e[~m].mean())>=obs-1e-12
    return obs,c,t
out=[]
for y in ["return_any","return_half"]:
    est=dict(zip(R[R.outcome==y].episode,R[R.outcome==y].coef))
    m=np.array(list(est.values()))
    # sign/permutation test that the mean episode gap is > 0: exact sign-flip test
    obs=m.mean(); flips=[np.mean(m*np.array(s)) for s in itertools.product([1,-1],repeat=len(m))]
    p_mean=np.mean([f>=obs-1e-12 for f in flips])
    for name,cls in [("recorded before results",PRE),("explicit lifting act (post hoc)",POST)]:
        o,c,t=perm(est,cls); out.append(dict(outcome=y,classification=name,gap=round(o,3),p=f"{c}/{t} = {c/t:.3f}"))
    out.append(dict(outcome=y,classification="all 8: mean gap > 0 (sign-flip)",gap=round(obs,3),p=f"{p_mean:.3f}"))
    # pooled by recorded classification
    V["grp"]=V.episode.map(PRE); V["tr_a"]=V.treated*V.grp; V["tr_b"]=V.treated*(1-V.grp)
    r=pf.feols(f"{y} ~ tr_a + tr_b | ek",data=V,vcov={"CRV1":"ek"})
    out.append(dict(outcome=y,classification="pooled, recorded classes: state / informal",gap=f"{r.coef()['tr_a']:.3f} ({r.se()['tr_a']:.3f}) / {r.coef()['tr_b']:.3f} ({r.se()['tr_b']:.3f})",p=""))
T=pd.DataFrame(out); T.to_csv(D+"return_tests_rebuilt.csv",index=False); print(T.to_string())
