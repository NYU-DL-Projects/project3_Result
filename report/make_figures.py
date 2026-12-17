"""Rebuild the six report figures from the saved experiment outputs.

Run with Python 3, NumPy, pandas, SciPy and Matplotlib. No GPU, model
loading, dataset downloads or evaluation. The rendered figures are included
for standalone builds. Use Matplotlib's built-in TrueType fonts for portable PDFs.
"""
from pathlib import Path
import shutil
import warnings

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
ROOT = HERE.parent / "result"
Q = ROOT / "02_quantity/full/test"
D = ROOT / "03_diversity/full/test"
W = ROOT / "04_weighting/full"
P = ROOT / "09_placement/full/validation"
EXAMPLE = D.parent / "p5_k6_prkan_ce_s0"
NAVY, TEAL, GOLD, MUTED = "#192F45", "#00786F", "#B74B20", "#4B6074"
GRID, LIGHT, BLUE = "#D3DEE5", "#E6F4F1", "#496398"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2, "text.color": NAVY,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": NAVY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "axes.linewidth": 0.75, "grid.color": GRID,
    "grid.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "lines.linewidth": 1.9, "pdf.fonttype": 42,
    "axes.axisbelow": True, "savefig.facecolor": "white"})

def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"Creator": "Project 3", "CreationDate": None})
    plt.close(fig)

def label(ax, x, y, s, col=NAVY, sz=10.5, ha="center", **kwargs):
    ax.text(x, y, s, color=col, fontsize=sz*.885, ha=ha, va="center", **kwargs)

def accuracy_axis(ax, ticks=(0,20,40,60,80,100)):
    ax.set_yticks(ticks)
    ax.set_ylim(0, 105)
    ax.grid(axis="y")
    ax.set_ylabel("Accuracy (%)", labelpad=6)

def design():
    """Counts for zeros. Palette comes directly from the plotted seed."""
    fig, ax = plt.subplots(figsize=(6.5, 1.52))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set(xlim=(-1.65,9.55), ylim=(-0.45,3.42))
    ax.axis("off")
    with np.load(EXAMPLE / "test.npz", allow_pickle=False) as a:
        palette = a["palette"]
    for x, lo, hi, tag in [(0,-.46,.46,"Base"),(3.5,.54,6.46,"Extra colors available for training"),
                           (8,6.54,9.46,"Held out")]:
        label(ax,x,3.1,tag,TEAL if x==8 else NAVY,10.6,weight="bold")
        ax.plot([lo,hi],[2.8]*2,c=TEAL if x==8 else GRID,lw=1.1)
    for j in range(10):
        ax.add_patch(Rectangle((j-.44,2.32),.88,.26,fc=palette[j]))
        label(ax,j,2.01,f"+{j}" if j else "0",MUTED,9.6)
    label(ax,-1.55,2.01,"Offset",MUTED,9.6,ha="left")
    for row, k in enumerate([1,3,6]):
        owner = Q if k==1 else D
        p = owner.parent / f"p5_k{k}_prkan_ce_s0" / "pair_counts.csv"
        vals = pd.read_csv(p).set_index("digit").loc[0].values
        assert sum(vals)==4800 and vals[0]==4560 and not vals[7:].any()
        y=1.38-row*.69
        label(ax,-1.55,y,"K = "+str(k),NAVY,10.4,ha="left",weight="bold")
        for j,n in enumerate(vals):
            bg = NAVY if j==0 else (LIGHT if n else ("#F9EDE6" if j>=7 else "#F3F6F8"))
            ax.add_patch(Rectangle((j-.44,y-.29),.88,.58,fc=bg))
            label(ax,j,y,f"{n:,}" if n else ("test" if j>=7 else "–"),
                  "white" if j==0 else (TEAL if n else GOLD if j>=7 else MUTED),
                  9.6 if j>=7 else 10,weight="bold" if n else "regular")
    save(fig,"design")

def quantity():
    df=pd.read_csv(Q/"runs.csv")
    # A single IEEE column is about 3.5 inches wide.
    fig,ax=plt.subplots(figsize=(3.7,2.2))
    fig.subplots_adjust(left=.165,bottom=.235,right=.98,top=.956)
    accuracy_axis(ax)
    ax.tick_params(labelsize=8.3)
    ax.set_ylabel("Accuracy (%)", fontsize=8.7, labelpad=3)
    x=np.arange(7)
    ax.set(xticks=x,xticklabels=["0","0.5","1","2","5","10","20"],xlim=(-.27,7.46))
    ax.set_xlabel("Counterexamples in training (%)", fontsize=8.7, labelpad=4)
    for field,col,m in [("shared_alt",BLUE,"s"),("probe",TEAL,"o")]:
        g=df.groupby("p")[field].agg(["mean","std"])
        ax.errorbar(x,g["mean"],yerr=g["std"],color=col,marker=m,ms=5.4,
                    elinewidth=.95,capsize=3,mec="white",mew=.75)
        ax.plot(x,g["mean"],ls="none",marker=m,color=col,ms=4.5)
    ax.plot(0,df[df.p==0].shared_alt.mean(),marker="s",mfc="white",mec=BLUE,mew=1.3,ms=5)
    label(ax,2.64,70,"Single alternative",BLUE,9.4,weight="bold")
    label(ax,4.45,9,"Held-out pairs",TEAL,9.4,weight="bold")
    last=df[df.p==20]
    hi,lo=last.shared_alt.mean(),last.probe.mean()
    ax.plot([6.24,6.35,6.35,6.24],[lo,lo,hi,hi],lw=1,color=GOLD)
    label(ax,6.96,73,f"{hi-lo:.2f}",GOLD,8.9,weight="bold")
    label(ax,6.96,63,"pp",GOLD,8.7)
    save(fig,"quantity")

def diversity():
    df=pd.read_csv(D/"runs.csv")
    pairs=pd.read_csv(D/"primary_pairs.csv").sort_values("seed")
    v=pairs.K6_pct-pairs.K1_pct
    np.testing.assert_allclose(v,pairs.K6_minus_K1_pp)
    np.testing.assert_array_equal(pairs.seed, np.arange(10))
    assert np.isfinite(v).all()
    h=t.ppf(.975,9)*v.std()/np.sqrt(10)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.64),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.104,bottom=.195,right=.991,top=.805,wspace=.30)
    for ax,s in [(a,"a   Held-out accuracy (%)"),(b,"b   Paired gain (pp)")]:
        label(ax,-.10,1.24,s,NAVY,11,ha="left",weight="bold",transform=ax.transAxes)
    a.set(xticks=np.arange(6),xticklabels=["0.5","1","2","5","10","20"],xlim=(-.2,6.3),
          ylim=(0,100),yticks=range(0,101,20),xlabel="Counterexamples (%)")
    a.grid(axis="y")
    a.axvspan(2.75,3.25,color=LIGHT,zorder=-1)
    for k,col,m in [(1,GOLD,"s"),(3,BLUE,"^"),(6,TEAL,"o")]:
        g=df[df.k==k].groupby("p").probe.mean()
        a.plot(range(6),g,marker=m,ms=4.7,c=col)
        label(a,5.27,g.iloc[-1],"K="+str(k),col,9.2,ha="left",weight="bold")
    lo = min(-1, 10*np.floor(min(v.min(), v.mean()-h)/10))
    hi = max(50, 10*np.ceil(max(v.max(), v.mean()+h)/10))
    b.set(xticks=range(10),xlim=(-.55,9.55),ylim=(lo,hi),xlabel="Paired seed")
    if (lo,hi)==(-1,50):
        b.set_yticks(range(0,51,10))
    b.grid(axis="y")
    b.axhspan(v.mean()-h,v.mean()+h,color="#B9E2DA",lw=0)
    b.axhline(v.mean(),c=TEAL,lw=1.3)
    b.axhline(0,c=MUTED,lw=.8)
    b.scatter(range(10),v,s=26,color=NAVY,edgecolor="white",lw=.7,zorder=4)
    # Leave room for annotations when a rerun has small or negative effects.
    if min(v.min(), v.mean()-h) > 25:
        y1,y2 = 21,14
    else:
        top = max(v.max(), v.mean()+h, 0)
        space = max(top-lo, 30)
        y1,y2 = top+.34*space,top+.16*space
        b.set_ylim(lo,top+.5*space)
    label(b,4.5,y1,f"Mean  {v.mean():+.2f} pp",TEAL,10.7,weight="bold")
    label(b,4.5,y2,f"95% CI   {v.mean()-h:.2f} to {v.mean()+h:.2f}",MUTED,9.35)
    save(fig,"diversity")

def failure():
    # Preserve the original Colab PNG. The TeX source displays its first row.
    with np.load(EXAMPLE / "test.npz",allow_pickle=False) as data:
        y,pred=data["truth"],data["pred"]
        ids=np.flatnonzero((y==0)&(pred[0]==y)&(pred[7:]!=y).any(axis=0))
        if not len(ids) or ids[0]!=13 or pred[:,13].tolist()!=[0]*9+[9]:
            warnings.warn("The first failure changed. Update Figure 4 labels and the example in report.tex.")
    shutil.copyfile(EXAMPLE/"test_failures.png", OUT/"failure_examples.png")
    df=pd.read_csv(D/"probe_error_summary.csv").query("p==5").sort_values("k")
    trans=pd.read_csv(D/"neighbor_transitions.csv").query("p==5 and k==6").reset_index(drop=True)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.14),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.084,right=.956,top=.77,bottom=.175,wspace=.42)
    label(a,-.184,1.28,"a   Outcomes on held-out pairs (%)",ha="left",weight="bold",transform=a.transAxes)
    label(b,-.25,1.28,"b   Gain by neighbors seen (pp)",ha="left",weight="bold",transform=b.transAxes)
    left=np.zeros(3)
    for name,col,txt in [("correct",TEAL,"white"),("owner",GOLD,"white"),("other","#CDDCEB",NAVY)]:
        vals=df[name+"_mean"].values
        a.barh([2,1,0],vals,left=left,height=.67,color=col)
        for i,v in enumerate(vals):
            label(a,left[i]+v/2,2-i,f"{v:.1f}",txt,8.75,weight="bold")
        left+=vals
    np.testing.assert_allclose(left,100)
    a.set(yticks=[2,1,0],yticklabels=["K=1","K=3","K=6"],xticks=[],xlim=(0,100),ylim=(-.55,2.55))
    a.spines["bottom"].set_visible(False)
    for x,tag,col in [(.01,"Correct",TEAL),(.34,"Owner",GOLD),(.67,"Other","#A9BDD1")]:
        a.scatter(x,-.17,s=40,marker="s",c=col,clip_on=False,transform=a.transAxes)
        label(a,x+.052,-.17,tag,sz=9.6,ha="left",transform=a.transAxes)
    for j,r in trans.iterrows():
        col=TEAL if r.seen_neighbors>r.seen_neighbors_k1 else BLUE
        b.plot([0,r.correct_pp],[5-j]*2,c=col,lw=1.5)
        b.scatter(r.correct_pp,5-j,s=25,c=col)
        label(b,r.correct_pp+3,5-j,f"{r.correct_pp:.1f}",col,9.3,ha="left",weight="bold")
    b.set_yticks(range(5,-1,-1),[f"{int(r.seen_neighbors_k1)} → {int(r.seen_neighbors)}" for _,r in trans.iterrows()])
    b.set(ylim=(-.6,5.6),xlim=(0,84),xticks=[0,20,40,60,80])
    b.grid(axis="x")
    save(fig,"errors")

def placement():
    pairs=pd.read_csv(P/"placement_paired.csv")
    ring=next(P.parent.glob("p5_ring111111_prkan_ce_s10/validation.npz"))
    with np.load(ring,allow_pickle=False) as f:
        colors=f["palette"]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.5,2.35),gridspec_kw={"width_ratios":[1,1.62]})
    fig.subplots_adjust(left=.014,right=.978,top=.81,bottom=.19,wspace=.32)
    a.set_aspect("equal")
    a.set(xlim=(-1.47,1.47),ylim=(-1.44,1.44))
    a.axis("off")
    label(a,.5,1.19,"a   Ordered palette",weight="bold",transform=a.transAxes)
    a.add_patch(Circle((0,0),1,ec=GRID,fc="white",lw=1.3))
    for j in range(10):
        theta=np.pi/2-(j-8)*np.pi/5
        x,y=np.cos(theta),np.sin(theta)
        if j>=7:a.add_patch(Circle((x,y),.246,ec=NAVY,lw=1.15,fc="white"))
        a.add_patch(Circle((x,y),.178,fc=colors[j],ec="none"))
        label(a,x*1.39,y*1.39,str(j),sz=9.6,weight="bold")
    label(a,0,.14,"Center",sz=10.3,weight="bold")
    label(a,0,-.19,"offset 8",sz=10.1)
    label(a,.5,-.17,"Outlined colors are held out",MUTED,9.5,transform=a.transAxes)
    label(b,-.155,1.19,"b   Paired accuracy change (pp)",weight="bold",ha="left",transform=b.transAxes)
    b.set(xlim=(-9,69),ylim=(-.7,5.7),xticks=[0,20,40,60])
    b.grid(axis="x")
    b.axvline(0,lw=.9,color=MUTED)
    tags=[]
    for idx,(comp,color) in enumerate([("D minus C",TEAL),("B minus A",GOLD)]):
        for j,metric in enumerate(["offset_7","center","offset_9"]):
            r=pairs[(pairs.comparison==comp)&(pairs.metric==metric)].iloc[0]
            y=5-idx*3-j
            tags.append(("D − C" if idx==0 else "B − A")+"    +"+str(7+j))
            b.errorbar(r.mean_pp,y,xerr=r.ci95_high_pp-r.mean_pp,fmt="o" if idx==0 else "s",
                       color=color,ms=4.6,elinewidth=1.5,capsize=2.7)
            outside=r.mean_pp<50
            label(b,r.ci95_high_pp+2.8 if outside else r.ci95_low_pp-2.8,y,
                  f"{r.mean_pp:+.2f}".replace("-","−"),color,9.5,ha="left" if outside else "right",weight="bold")
    b.set_yticks(range(5,-1,-1),tags)
    b.tick_params(axis="y",labelsize=8.5)
    b.axhline(2.5,color=GRID,lw=.7)
    save(fig,"placement")

def learning():
    runs=pd.read_csv(W/"validation/runs.csv")
    e=[1,5,10,15,20]
    curves={}
    for name,g in runs.query("p==5 and k==6").groupby("method"):
        data=[pd.read_csv(next(ROOT.glob("*/full/"+run+"/history.csv"))).set_index("epoch").loc[e,"probe"] for run in g.id]
        assert len(data)==3
        curves[name]=np.stack(data).mean(0)
    fig,ax=plt.subplots(figsize=(3.22,1.79))
    fig.subplots_adjust(left=.118,right=.951,top=.84,bottom=.179)
    ax.set(xticks=e,yticks=[30,50,70,90],xlim=(.3,21),ylim=(25,95))
    ax.grid(axis="y")
    for name,color,m in [("ce",BLUE,"s"),("weighted",TEAL,"o")]:
        ax.plot(e,curves[name],color=color,marker=m,ms=4.3)
    label(ax,.0,1.15,"Validation accuracy (%)",NAVY,10,ha="left",weight="bold",transform=ax.transAxes)
    label(ax,13,91,"Weighted CE",TEAL,9.6,weight="bold")
    label(ax,14,57,"CE",BLUE,9.5,weight="bold")
    label(ax,20.8,33,"Epoch",MUTED,9.3,ha="right")
    save(fig,"learning")

if __name__=="__main__":
    design()
    quantity()
    diversity()
    failure()
    placement()
    learning()
