"""Table 4, Figure 3 and robustness numbers for the return analysis (half-share primary, any-shipment secondary)."""
import pandas as pd, numpy as np, itertools, json, pyfixest as pf, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"]="serif"
A=pd.read_csv("data/episodes/units_rebuilt.csv.gz",dtype={"k":str})
PRE={"QAT_imports":1,"RUS_TUR":1,"JPN_KOR":1,"CHN_AUS":1,"CHN_NOR":1,"SAU_TUR":0,"DNK_KWT":0,"DNK_SAU":0}
POST={"QAT_imports":1,"RUS_TUR":1,"JPN_KOR":1,"CHN_AUS":1,"SAU_TUR":1,"CHN_NOR":0,"DNK_KWT":0,"DNK_SAU":0}
ORDER=["QAT_imports","RUS_TUR","JPN_KOR","CHN_AUS","CHN_NOR","SAU_TUR","DNK_KWT","DNK_SAU"]
def prep(V):
    V=V.copy(); V["ek"]=V.episode+"_"+V.k
    V["return_any"]=(V.y_post>-1.9).astype(int); V["return_half"]=(V.s_post>=0.5*V.s_pre).astype(int); return V
def ests(V,y):
    out={}
    for e,g in V.groupby("episode"):
        r=pf.feols(f"{y} ~ treated | ek",data=g,vcov={"CRV1":"ek"}); out[e]=(r.coef().iloc[0],r.se().iloc[0],r._N)
    return out
def perm(est,cls,eps=None):
    k=[x for x in ORDER if x in est and (eps is None or x in eps)]; e=np.array([est[x] for x in k]); g=np.array([cls[x] for x in k],bool)
    obs=e[g].mean()-e[~g].mean(); c=t=0
    for comb in itertools.combinations(range(len(k)),g.sum()):
        m=np.zeros(len(k),bool); m[list(comb)]=True; t+=1; c+=(e[m].mean()-e[~m].mean())>=obs-1e-12
    return dict(gap=obs,count=c,total=t,p=c/t)
def signflip(m):
    m=np.array(m); obs=m.mean(); f=[np.mean(m*np.array(s)) for s in itertools.product([1,-1],repeat=len(m))]
    return dict(mean=obs,p=float(np.mean([x>=obs-1e-12 for x in f])))
def pooled(V,y,cls):
    V=V.copy(); V["g"]=V.episode.map(cls); V["ta"]=V.treated*V.g; V["tb"]=V.treated*(1-V.g)
    r=pf.feols(f"{y} ~ ta + tb | ek",data=V,vcov={"CRV1":"ek"}); r0=pf.feols(f"{y} ~ treated | ek",data=V,vcov={"CRV1":"ek"})
    return dict(a=r.coef()["ta"],a_se=r.se()["ta"],b=r.coef()["tb"],b_se=r.se()["tb"],all=r0.coef().iloc[0],all_se=r0.se().iloc[0],N=r0._N)
R={}
V=prep(A[A.y_dur<=-1.9])
R["n_vanished"]=len(V); R["n_vanished_dispute"]=int(V.treated.sum()); R["n_vanished_placebo"]=int((V.treated==0).sum())
for y in ["return_half","return_any"]:
    est=ests(V,y); m={e:v[0] for e,v in est.items()}
    R[y]=dict(by_episode={e:dict(coef=v[0],se=v[1],N=v[2],n_d=int(V[(V.episode==e)&(V.treated==1)].shape[0]),
        n_p=int(V[(V.episode==e)&(V.treated==0)].shape[0]),rate_d=V[(V.episode==e)&(V.treated==1)][y].mean(),
        rate_p=V[(V.episode==e)&(V.treated==0)][y].mean()) for e,v in est.items()},
        signflip=signflip(list(m.values())),perm_pre=perm(m,PRE),perm_post=perm(m,POST),
        pooled_pre=pooled(V,y,PRE),pooled_post=pooled(V,y,POST),
        drop_one_pre={e:perm(m,PRE,[x for x in ORDER if x!=e]) for e in ORDER})
# robustness on primary outcome
rob={}
for lab,sub in [("cut-1.5",A[A.y_dur<=-1.5]),("cut-1.99",A[A.y_dur<=-1.99]),("rising",A[(A.y_dur<=-1.9)&(A.pretrend>0)])]:
    W=prep(sub); m={e:v[0] for e,v in ests(W,"return_half").items()}
    rob[lab]=dict(by_episode=m,signflip=signflip(list(m.values())),perm_pre=perm(m,PRE),pooled_pre=pooled(W,"return_half",PRE))
R["robust_half"]=rob
json.dump(R,open("output/episodes/return_results.json","w"),indent=1,default=float)
# Figure 3
lab={"QAT_imports":"Qatar (SAU, UAE)","RUS_TUR":"Russia–Türkiye","JPN_KOR":"Japan–Korea","CHN_AUS":"China–Australia",
     "CHN_NOR":"China–Norway","SAU_TUR":"Saudi Arabia–Türkiye","DNK_KWT":"Kuwait–Denmark","DNK_SAU":"Saudi Arabia–Denmark"}
fig,ax=plt.subplots(figsize=(7,4.6)); yy=np.arange(len(ORDER))[::-1]
for off,y,mk,name in [(0.15,"return_half","o","Half of earlier share recovered (primary)"),(-0.15,"return_any","s","Any shipments resumed")]:
    b=R[y]["by_episode"]; c=[b[e]["coef"] for e in ORDER]; s=[b[e]["se"] for e in ORDER]
    ax.errorbar(c,yy+off,xerr=1.96*np.array(s),fmt=mk,color="black" if y=="return_half" else "grey",mfc="black" if y=="return_half" else "white",capsize=2,label=name)
ax.axvline(0,color="black",lw=0.7); ax.axhline(2.5,color="grey",lw=0.6,ls="--")
ax.set_yticks(yy); ax.set_yticklabels([lab[e] for e in ORDER],fontsize=9)
ax.text(0.98,2.6,"State measure",transform=ax.get_yaxis_transform(),ha="right",va="bottom",fontsize=8)
ax.text(0.98,2.4,"Informal / consumer",transform=ax.get_yaxis_transform(),ha="right",va="top",fontsize=8)
ax.set_xlabel("Return rate, dispute-hit minus ordinary exits (within product)",fontsize=9); ax.legend(fontsize=8,loc="lower right",frameon=False,bbox_to_anchor=(1,0.02))
plt.tight_layout(); plt.savefig("output/episodes/fig3_return.png",dpi=300); plt.savefig("output/episodes/Figure_2.tif",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
print(json.dumps({k:R[k] for k in ["n_vanished","n_vanished_dispute","n_vanished_placebo"]}))
for y in ["return_half","return_any"]:
    print(y,{k:{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in R[y][k].items()} for k in ["signflip","perm_pre","perm_post","pooled_pre","pooled_post"]})
    print(" drop-one pre:",{e:"%.3f/%d/%d"%(d["p"],d["count"],d["total"]) for e,d in R[y]["drop_one_pre"].items()})
for k,v in rob.items(): print(k,{e:round(x,3) for e,x in v["by_episode"].items()},v["signflip"],{a:round(b,3) for a,b in v["perm_pre"].items()},{a:round(b,3) for a,b in v["pooled_pre"].items()})
