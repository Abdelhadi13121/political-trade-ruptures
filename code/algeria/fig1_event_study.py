"""Figure 1: monthly event study (Eq. 1), from output/algeria/event_study_aggregate.csv written by s10_aggregate.py."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="serif"
import sys; src=sys.argv[1] if len(sys.argv)>1 else "output/algeria/event_study_aggregate.csv"; out=sys.argv[2] if len(sys.argv)>2 else "output/algeria/"
e=pd.read_csv(src); e["d"]=pd.PeriodIndex(e.period,freq="M").to_timestamp()
ref=pd.DataFrame({"d":pd.period_range("2021-03","2022-02",freq="M").to_timestamp(),"coef":0.0,"se":0.0})
e=pd.concat([e,ref]).sort_values("d")
fig,ax=plt.subplots(figsize=(7,3.6))
ax.fill_between(e.d,e.coef-1.96*e.se,e.coef+1.96*e.se,color="#c8c8c8",lw=0); ax.plot(e.d,e.coef,color="black",lw=1)
ax.axvspan(pd.Timestamp("2021-03-01"),pd.Timestamp("2022-02-28"),color="#ececec",zorder=0)
ax.text(pd.Timestamp("2021-04-01"),-1.15,"Reference\nperiod",fontsize=8,color="#444")
for d,lab,y,ha,dx in [("2022-06-08","Payment block\n(Jun 2022)",-1.7,"left",25),("2024-01-15","Partial easing\n(Jan 2024)",-1.0,"right",-25),("2024-11-15","Lifting\n(Nov 2024)",-1.7,"left",25)]:
    ax.axvline(pd.Timestamp(d),ls="--",lw=0.8,color="#555"); ax.text(pd.Timestamp(d)+pd.Timedelta(days=dx),y,lab,fontsize=7.5,va="bottom",ha=ha)
ax.axhline(0,ls=":",lw=0.8,color="black"); ax.set_ylabel("PPML coefficient (log points)"); ax.set_ylim(-4.5,0.9)
plt.tight_layout(); plt.savefig(out+"fig1_event_study.png",dpi=300); plt.savefig(out+"Figure_1.tif",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
