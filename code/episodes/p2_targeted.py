"""Section 5.3 / Figure 3: products targeted by name, against the seller's other HS4 headings in the same market.
Unit = targeted product group or placebo HS4 heading. For each unit: buyer's imports from each supplier, summed over the unit's HS6 lines,
PPML  v_ot = exp(sum_phase b_phase * 1[o=target, t in phase] + alpha_o + lambda_t).  Estimates are relative to the buyer's other suppliers.
Years: a year belongs to the episode if the measure covered at least half of it. Pre = a-3..a-1 (reference), drift = a-5..a-4,
during = a..b, after 1-2 = b+1..b+2, after 3+ = b+3..last. China and Korea extended to 2025 with UN Comtrade importer data,
chain-linked per unit and supplier by the 2024 ratio BACI/Comtrade (HS6 lines mapped to HS2002 and HS2022 codes of the same unit).
Placebo headings: other HS4 headings the seller sold to the buyer in >= 2 of the 3 pre years, with >= 2 other suppliers; same dates.
Rank p = (1 + #placebo headings with estimate <= target) / (1 + #placebo headings)."""
import pandas as pd, numpy as np, pyfixest as pf, warnings, json; warnings.filterwarnings("ignore")
D="data/episodes/"; CT="data/episodes/annual_2024_2025.csv"
# group: (episode file, seller codes, buyer, a, b, HS2002 HS6 prefixes, HS2022 HS6 prefixes)
G={"Norwegian salmon (China)":("CHN_NOR",[579],156,2011,2016,["030212"],None),
   "Australian barley":("CHN_AUS",[36],156,2020,2023,["1003"],["1003"]),
   "Australian wine":("CHN_AUS",[36],156,2021,2023,["2204"],["2204"]),
   "Australian coal":("CHN_AUS",[36],156,2021,2022,["2701"],["2701"]),
   "Australian logs":("CHN_AUS",[36],156,2021,2022,["4403"],["4403"]),
   "Australian lobster":("CHN_AUS",[36],156,2021,2024,["030611","030621"],["030611","030612","030631","030632"]),
   "Australian beef":("CHN_AUS",[36],156,2020,2023,["0201","0202"],["0201","0202"]),
   "Australian cotton":("CHN_AUS",[36],156,2021,2023,["5201"],["5201"]),
   "Japanese hydrogen fluoride (Korea)":("JPN_KOR",[392],410,2020,2022,["281111"],["281111"]),
   "Japanese resist (Korea)":("JPN_KOR",[392],410,2020,2022,["370790"],["370790"]),
   "Japanese polyimide film (Korea)":("JPN_KOR",[392],410,2020,2022,["392099"],["392099"])}
TARGET_H4={"CHN_NOR":{"0302"},"CHN_AUS":{"1003","2204","2701","4403","0306","0201","0202","5201"},"JPN_KOR":{"2811","3707","3920"}}
cache={}
def load(f,buyer):
    if f not in cache:
        x=pd.read_csv(D+"ep_%s.csv.gz"%f,dtype={"k":str}); x["v"]=pd.to_numeric(x.v,errors="coerce").fillna(0)
        cache[f]=x[x.j==buyer].copy()
    return cache[f]
ct=pd.read_csv(CT,dtype={"hs6":str}); ct=ct[(ct.hs6!="999999")&(ct.partner!=0)]
def unit_panel(f,T,buyer,codes02,codes22,a):
    b=load(f,buyer); u=b[b.k.str.startswith(tuple(codes02))].copy(); u["o"]=np.where(u.i.isin(T),"T",u.i.astype(str))
    y=u.groupby(["o","t"]).v.sum().reset_index(); y["v"]=y.v*1000  # kUSD -> USD
    if codes22 is not None and buyer in (156,410):
        c=ct[(ct.reporter==buyer)&ct.hs6.str.startswith(tuple(codes22))].copy(); c["o"]=np.where(c.partner.isin(T),"T",c.partner.astype(str))
        c=c.groupby(["o","year"]).value_usd.sum().unstack().reindex(columns=[2024,2025]).fillna(0)
        b24=y[y.t==2024].set_index("o").v; ratio=(b24.reindex(c.index)/c[2024]).replace([np.inf,-np.inf],np.nan)
        tot_ratio=b24.reindex(c.index).sum()/c[2024].sum() if c[2024].sum()>0 else 1.0
        v25=c[2025]*ratio.fillna(tot_ratio); y=pd.concat([y,pd.DataFrame({"o":v25.index,"t":2025,"v":v25.values})])
    return y
def estimate(y,a,b,last):
    pre=y[y.t.between(a-3,a-1)].groupby("o").v.sum(); sup=pre[pre>0].index
    if "T" not in sup or len(sup)<3: return None
    yrs=range(max(a-5,2002),last+1); idx=pd.MultiIndex.from_product([sup,yrs],names=["o","t"])
    p=y[y.o.isin(sup)].groupby(["o","t"]).v.sum().reindex(idx,fill_value=0).reset_index()
    if last==2025:  # suppliers not reported in Comtrade 2025 are missing, not zero
        have=set(y[(y.t==2025)].o); p=p[(p.t<2025)|p.o.isin(have)]
    ph={"drift":(a-5,a-4),"during":(a,b),"a12":(b+1,b+2),"a3p":(b+3,last)}
    cols=[]
    for k,(lo,hi) in ph.items():
        if hi<lo or lo<2002 or not p.t.between(lo,hi).any(): continue
        p["T_"+k]=((p.o=="T")&p.t.between(lo,hi)).astype(float); cols.append("T_"+k)
    try: m=pf.fepois("v ~ "+"+".join(cols)+" | o + t",data=p,vcov="hetero")
    except Exception: return None
    co=m.coef(); return {k[2:]:co[k] for k in cols if k in co and np.isfinite(co[k])}
res={}
for name,(f,T,buyer,a,b,c02,c22) in G.items():
    ext = c22 is not None and buyer in (156,410); last=2025 if ext else 2024
    tgt=estimate(unit_panel(f,T,buyer,c02,c22,a),a,b,last)
    bb=load(f,buyer); s=bb[bb.i.isin(T)&bb.t.between(a-3,a-1)&(bb.v>0)].copy(); s["h4"]=s.k.str[:4]
    h4=s.groupby("h4").t.nunique(); h4=[h for h in h4[h4>=2].index if h not in TARGET_H4[f]]
    plac={}
    for h in h4:
        e=estimate(unit_panel(f,T,buyer,[h],[h] if ext else None,a),a,b,last)
        if e: e["pre_musd"]=s[s.h4==h].v.sum()/3/1000; plac[h]=e
    out={}
    for k,v in tgt.items():
        pv=np.array([e[k] for e in plac.values() if k in e])
        out[k]=dict(pct=100*(np.exp(v)-1),rank_p=(1+np.sum(pv<=v))/(1+len(pv)),n_plac=len(pv),plac_median_pct=100*(np.exp(np.median(pv))-1))
    tpre=s[s.k.str.startswith(tuple(c02))].v.sum()/3/1000
    out_big={}
    for k,v in tgt.items():
        pv=np.array([e[k] for e in plac.values() if k in e and e["pre_musd"]>=1])
        out_big[k]=dict(pct=100*(np.exp(v)-1),rank_p=(1+np.sum(pv<=v))/(1+len(pv)),n_plac=len(pv),plac_median_pct=100*(np.exp(np.median(pv))-1))
    res[name]=dict(a=a,b=b,last=last,pre_musd=tpre,phases=out,phases_1musd=out_big,placebo=plac)
    print("   >=1 MUSD headings:",{k:(round(v["rank_p"],3),v["n_plac"],round(v["plac_median_pct"])) for k,v in out_big.items()},flush=True)
    print(name,{k:(round(v["pct"]),round(v["rank_p"],3),v["n_plac"],round(v["plac_median_pct"])) for k,v in out.items()},flush=True)
json.dump(res,open("output/episodes/targeted.json","w"),indent=1,default=float)
