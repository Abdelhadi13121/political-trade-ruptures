"""Table 3 (Eq. 4): buyer's imports from the targeted supplier vs its 20 largest other suppliers, PPML, BACI HS02 V202601.
FE supplier x product and product x year; reference = rest of world pooled and the three pre-episode years.
Phases: drift (a-5..a-4), during (a..b), 1-2 years after (b+1..b+2), 3-5 years after (b+3..b+5; n/a if fewer than 3 post years).
p = share of the 21 suppliers (target + placebos) whose estimate is <= the target's (one-sided, min 1/21)."""
import pandas as pd, numpy as np, pyfixest as pf, warnings, sys, json; warnings.filterwarnings("ignore")
D="data/episodes/"
EP={"DNK_KWT":("DNK_cartoons",[208],[414],2006,2006),"DNK_SAU":("DNK_cartoons",[208],[682],2006,2006),
 "SAU_TUR":("SAU_TUR",[792],[682],2020,2022),"QAT_imports":("QAT_blockade",[682,784],[634],2017,2020),
 "RUS_TUR":("RUS_TUR",[792],[643],2016,2017),"CHN_NOR":("CHN_NOR",[579],[156],2010,2016),
 "CHN_AUS":("CHN_AUS",[36],[156],2020,2023),"JPN_KOR":("JPN_KOR",[392],[410],2019,2022)}
def run(e,n_plac=20,shift=0,cache={}):
    f,T,S,a,b=EP[e]
    key=(f,tuple(S))
    if key not in cache:
        cache.clear(); parts=[]
        for ch in pd.read_csv(D+"ep_%s.csv.gz"%f,dtype={"k":str},chunksize=2_000_000):
            parts.append(ch[ch.j.isin(S)])
        x=pd.concat(parts); x["v"]=pd.to_numeric(x.v,errors="coerce").fillna(0).astype("float32"); cache[key]=x
    df=cache[key]; last=int(df.t.max()); r0,r1=a-3-shift,a-1-shift
    imp=df[df.j.isin(S)&df.t.between(a-5-shift,min(b+8,last))].copy(); imp["o"]=np.where(imp.i.isin(T),"T",imp.i.astype(str))
    pre=imp[(imp.o=="T")&imp.t.between(r0,r1)&(imp.v>0)].groupby("k").t.nunique(); prods=pre[pre>=2].index; imp=imp[imp.k.isin(prods)]
    top=imp[(imp.o!="T")&imp.t.between(r0,r1)].groupby("o").v.sum().nlargest(n_plac).index.tolist()
    imp["o"]=np.where(imp.o.isin(["T"]+top),imp.o,"ROW")
    g=imp.groupby(["o","k","t"]).v.sum().reset_index()
    # balanced panel of supplier x product x year so zeros enter PPML
    idx=pd.MultiIndex.from_product([g.o.unique(),prods,range(a-5-shift,min(b+8,last)+1)],names=["o","k","t"])
    g=g.set_index(["o","k","t"]).reindex(idx,fill_value=0).reset_index()
    g=g[g.groupby(["o","k"]).v.transform("sum")>0]          # all-zero supplier-product series carry no information in PPML
    g=g[g.groupby(["k","t"]).v.transform("sum")>0].copy()
    post_years=last-b; ph={"drift":(a-5-shift,a-4-shift),"during":(a,b),"p12":(b+1,b+2),"p35":(b+3,b+5)}
    if post_years<3: ph.pop("p35")
    cols=[]
    for o in ["T"]+top:
        for p_,(lo,hi) in ph.items():
            if lo<2002: continue
            c=f"d_{o}_{p_}"; g[c]=((g.o==o)&g.t.between(lo,hi)).astype(float); cols.append(c)
    g["ok"]=g.o+"_"+g.k; g["kt"]=g.k+"_"+g.t.astype(str)
    m=pf.fepois("v ~ "+"+".join(cols)+" | ok + kt",data=g,vcov={"CRV1":"k"})
    co=m.coef(); out={}
    for p_ in ph:
        tc=f"d_T_{p_}"
        if tc not in co: continue
        bt=co[tc]; bp=np.array([co[f"d_{o}_{p_}"] for o in top if f"d_{o}_{p_}" in co])
        out[p_]=dict(pct=100*(np.exp(bt)-1),se=m.se()[tc],plac_med=100*(np.exp(np.median(bp))-1),
                     p=(1+np.sum(bp<=bt))/(1+len(bp)),n_plac=len(bp))
    return dict(episode=e,n_products=len(prods),post_years=post_years,phases=out)
if __name__=="__main__" and len(sys.argv)>1:
    e=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else "base"
    r=run(e,n_plac=30) if mode=="p30" else run(e,shift=1) if mode=="shift" else run(e)
    json.dump(r,open(f"output/episodes/t3_{e}_{mode}.json","w"),indent=1,default=float)
    print(e,mode,{k:(round(v["pct"]),round(v["plac_med"]),round(v["p"],3)) for k,v in r["phases"].items()},flush=True)
elif __name__=="__main__":
    res={}
    for e in EP:
        res[e]=run(e); print(e,{k:(round(v["pct"]),round(v["plac_med"]),round(v["p"],3)) for k,v in res[e]["phases"].items()},flush=True)
    for e in ["DNK_KWT","DNK_SAU"]:
        r=run(e,n_plac=30); res[e+"_30"]=r; print(e,"30 placebos",{k:(round(v["pct"]),round(v["plac_med"]),round(v["p"],3)) for k,v in r["phases"].items()},flush=True)
    for e in EP:
        r=run(e,shift=1); res[e+"_shift"]=r; print(e,"ref shifted",{k:(round(v["pct"]),round(v["p"],3)) for k,v in r["phases"].items()},flush=True)
    json.dump(res,open("output/episodes/table3.json","w"),indent=1,default=float)
