"""Figure 3: targeted products, estimates from p2_targeted.py."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="serif"
R=json.load(open("output/episodes/targeted.json")); names=list(R)[::-1]
fig,ax=plt.subplots(figsize=(7,5.6)); y=np.arange(len(names)); h=0.26
for j,(ph,col,lab) in enumerate([("during","#262626","During"),("a12","#8c8c8c","1–2 years after"),("a3p","#d9d9d9","3+ years after")]):
    v=[R[n]["phases_1musd"].get(ph,{}).get("pct",np.nan) for n in names]
    ax.barh(y+(1-j)*h,v,height=h,color=col,edgecolor="black",linewidth=0.4,label=lab)
ax.axvline(0,color="black",lw=0.7); ax.set_yticks(y); ax.set_yticklabels(names,fontsize=9)
ax.set_xlabel("Change relative to the buyer's other suppliers (%)"); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.11),ncol=3,frameon=False,fontsize=8)
plt.tight_layout(); plt.savefig("output/episodes/fig3_targeted.png",dpi=300); plt.savefig("output/episodes/Figure_3.tif",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
