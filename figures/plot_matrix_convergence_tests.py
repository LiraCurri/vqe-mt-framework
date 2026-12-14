"""Fig. 2 of the paper (fig_matrix), and the figures of the supplement on convergence (fig_convergence) and on the
confirmatory tests (fig_tests), from the tables of the frozen analysis and fault_by_check_matrix_shots.csv.
Run fault_by_check_matrix.py first.

    python plot_matrix_convergence_tests.py
"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                   # figures are written next to this script
import csv, re
from decimal import Decimal, ROUND_HALF_UP
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","TeX Gyre Termes","Liberation Serif","DejaVu Serif"],
                     "mathtext.fontset":"stix","font.size":7.5,"pdf.fonttype":42,"axes.linewidth":0.5,"hatch.color":"#ffffff","hatch.linewidth":0.6})
INK="#191919"; MUTED="#666666"
PT=str(HERE.parent/"tables"/"vqe_tables")+os.sep
MX=[r for r in csv.DictReader(open(HERE/"fault_by_check_matrix_shots.csv")) if r["subject"]=="ising" and r["qubits"]=="4"]
KV=list(csv.DictReader(open(PT+"known_values.csv")))
def hu(x): return int(Decimal(str(x)).quantize(Decimal("1"),rounding=ROUND_HALF_UP))
def symk(run):
    x=[q for q in KV if q["check"]=="symmetry value" and q["block"]=="1b" and (q["subject"],q["n_qubits"],q["mode"],q["design"],q["run"])==("ising","4","shots","optimizer-shared",run)]
    return 100*float(x[0]["rate"]) if x else None
RELS=["NEG","R4","R5(a=-1)","R5(a=2)(b=-1)","R6a(reversed)","R6b(term=0)","R9","R6c"]
def vals(prog):
    r=[x for x in MX if x["program"]==prog][0]
    f=lambda k: float(r[k]) if r[k]!="" else None
    rel=[float(r[k]) for k in RELS if r[k]!=""]
    return [max(rel) if rel else None, f("zero_point"), symk(prog if prog!="FF" else "R0"), f("conformance"),
            f("fixed_energy"), f("setup76_shared"), f("final_shared"), f("trajectory_shared"), f("combined_time_shared"), f("symmetry_shared")]
ROWS=[("A1, A3, I1","symmetry value other than $+1$; outside",["A1","A3","I1"]),
      ("A8","symmetry value kept; outside",["A8"]),
      ("A2","symmetry value varies; inside",["A2"]),
      ("A4, A5","reparametrization; inside",["A4","A5"]),
      ("A7","tied parameters; inside",["A7"]),
      ("A6, C1","gates removed or kept at zero; mixed",["A6","C1"]),
      ("C2","gates moved, counts kept; mixed",["C2"]),
      ("M1, coupling","reported minimum preserved",["M1(term=0)"]),
      ("M1, field","reported minimum raised",["M1(term=3)"]),
      ("M2","reported minimum raised",["M2(term=0)"]),
      ("M3","reported minimum preserved",["M3"]),
      ("M4","reported minimum raised",["M4"]),
      ("M5","energy function unchanged",["M5"]),
      ("M6","reported minimum raised",["M6"]),
      ("M7","reported minimum lowered",["M7(group=0)"]),
      ("O1","perturbation tripled",["O1"]),
      ("O2","trust region disabled",["O2"]),
      ("O3","update sign flipped",["O3"]),
      ("O4 to O7","budget, learning rate, return rule",["O4","O5","O6","O7"]),
      ("O8","random stream",["O8"]),
      ("Fault-free","valid pair (R0): false alarms",["FF"])]
COLS=["Relations","Zero-point\nenergy","Symmetry\nvalue","Conformance","Fixed\nparameters","Setup\n(76 eval.)","Final\nvalue","Energy\ntrajectory","Combined\n(time)","Symmetry\ntrajectory"]
ramp=["#ffffff","#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"]
cmap=LinearSegmentedColormap.from_list("blue",ramp)
def heatmap():
    n=len(ROWS); cw=0.47; rh=0.116; left=2.72; top=0.5
    W=left+cw*len(COLS)+0.14; H=top+rh*n+0.08
    fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
    sep=[4]                                    # gap between "no trusted version" and "trusted version"
    def x0(j): return left+cw*j+(0.07 if j>=4 else 0)
    for j,c in enumerate(COLS):
        ax.text(x0(j)+cw/2,top-0.04,c,ha="center",va="bottom",fontsize=6.6,color=INK,linespacing=0.95)
    for a,b,t in((0,3,"No trusted version"),(4,9,"Trusted version")):
        xa,xb=x0(a)+0.02,x0(b)+cw-0.02
        ax.plot([xa,xb],[0.17,0.17],color=INK,lw=0.5); ax.text((xa+xb)/2,0.14,t,ha="center",va="bottom",fontsize=7.5,color=INK,fontweight="bold")
    ax.text(0.03,top-0.04,"Faults",ha="left",va="bottom",fontsize=7.5,fontweight="bold",color=INK)
    ax.text(0.83,top-0.04,"Property (labels)",ha="left",va="bottom",fontsize=7.5,fontweight="bold",color=INK)
    table=[]
    for i,(name,prop,progs) in enumerate(ROWS):
        y=top+rh*i+(0.05 if name=="Fault-free" else 0)
        ax.text(0.03,y+rh/2,name,ha="left",va="center",fontsize=7.5,color=INK)
        ax.text(0.83,y+rh/2,prop,ha="left",va="center",fontsize=7,color=MUTED if name!="Fault-free" else INK)
        per=[vals(p) for p in progs]; out=[name]
        if name=="Fault-free":                      # relations: every relation is a separate false-alarm rate, shown as a range
            r=[x for x in MX if x["program"]=="FF"][0]
            per=[[float(r[k])]+per[0][1:] for k in RELS if r[k]!=""]
        for j in range(len(COLS)):
            v=[p[j] for p in per if p[j] is not None]
            if not v:
                ax.add_patch(Rectangle((x0(j)+0.01,y+0.01),cw-0.02,rh-0.02,facecolor="#f3f3f3",edgecolor="none"))
                ax.text(x0(j)+cw/2,y+rh/2,"–",ha="center",va="center",fontsize=7,color=MUTED); out.append("--"); continue
            lo,hi=hu(min(v)),hu(max(v)); mean=sum(v)/len(v)
            txt=str(lo) if lo==hi else f"{lo}–{hi}"
            if name=="O8" and j==3: txt+="*"
            if name.startswith("O") and j==3: txt+="†"   # verdict fixed by P16
            ax.add_patch(Rectangle((x0(j)+0.01,y+0.01),cw-0.02,rh-0.02,facecolor=cmap(mean/100),edgecolor="none"))
            ax.text(x0(j)+cw/2,y+rh/2,txt,ha="center",va="center",fontsize=7,color="#ffffff" if mean>=55 else INK); out.append(txt)
        table.append(out)
    yy=top+rh*(n-1)+0.025; ax.plot([0.03,W-0.05],[yy,yy],color=INK,lw=0.4)
    fig.savefig("fig_matrix.pdf"); fig.savefig("fig_matrix.png",dpi=200); plt.close(fig)
    with open("fig_matrix_values.csv","w",newline="") as h:
        w=csv.writer(h); w.writerow(["faults"]+[c.replace("\n"," ") for c in COLS]); w.writerows(table)
    return W,H
def convergence():
    subj=["S1\n4 qubits","S1\n6 qubits","S1\n8 qubits","S2\n4 qubits","S3\n6 qubits"]
    B=list(csv.DictReader(open(PT+"baselines.csv")))
    keys=[("ising","4"),("ising","6"),("ising","8"),("h2","4"),("xxz","6")]
    inside=[];oracle=[]
    for s,n in keys:
        r=[x for x in B if x["block"]=="1b" and (x["subject"],x["n_qubits"],x["mode"],x["run"])==(s,n,"shots","source")][0]
        inside.append(100*(1-float(r["share_outside"]))); oracle.append(100*float(r["convergence_oracle"]))
    fig,ax=plt.subplots(figsize=(3.45,1.75)); fig.subplots_adjust(left=0.115,right=0.995,top=0.83,bottom=0.2)
    w=0.36; C1,C2="#257de0","#f47230"
    for i,(a,b) in enumerate(zip(inside,oracle)):
        ax.bar(i-w/2-0.015,a,w,color=C1,edgecolor="none"); ax.bar(i+w/2+0.015,b,w,color=C2,edgecolor="none",hatch="////",lw=0)
        ax.text(i-w/2-0.015,a+2,str(hu(a)),ha="center",va="bottom",fontsize=7,color=INK); ax.text(i+w/2+0.015,b+2,str(hu(b)),ha="center",va="bottom",fontsize=7,color=INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(subj,fontsize=7); ax.set_ylim(0,112); ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel("Fault-free source runs (%)",fontsize=7); ax.tick_params(length=2,width=0.5,colors=INK)
    ax.yaxis.grid(True,color="#e4e4e4",lw=0.4); ax.set_axisbelow(True)
    for s in("top","right"): ax.spines[s].set_visible(False)
    plt.rcParams["hatch.color"]="#ffffff"; plt.rcParams["hatch.linewidth"]=0.5
    h1=Rectangle((0,0),1,1,facecolor=C1); h2=Rectangle((0,0),1,1,facecolor=C2,hatch="////",edgecolor="#ffffff",lw=0)
    ax.legend([h1,h2],["end inside the correctness region","flagged by the convergence oracle"],loc="lower center",bbox_to_anchor=(0.5,0.98),ncol=2,frameon=False,fontsize=6.8,handlelength=1.2,columnspacing=1.2,borderaxespad=0)
    fig.savefig("fig_convergence.pdf"); fig.savefig("fig_convergence.png",dpi=220); plt.close(fig)
    return inside,oracle
def intervals():
    T=list(csv.DictReader(open(PT+"confirmatory.csv")))
    names={"H1 S1":"H1, S1","H1 S2":"H1, S2","H2 S1":"H2, S1","H2 S2":"H2, S2","H3 S1":"H3, S1","H3 S2":"H3, S2","H4a S1":"H4a, S1","H5 S1":"H5, S1","H5 S2":"H5, S2","H8 S1 under noise":"H8, S1, noise","H8 S1 without noise":"H8, S1, no noise","H10 (H3) S3":"H10, S3"}
    fig,ax=plt.subplots(figsize=(3.45,2.5)); fig.subplots_adjust(left=0.3,right=0.97,top=0.97,bottom=0.16)
    for i,r in enumerate(T):
        e,lo,hi=[100*float(r[k]) for k in("estimate","interval_low","interval_high")]; rej=r["rejected"]=="True"
        ax.plot([lo,hi],[i,i],color="#257de0",lw=1.4,solid_capstyle="butt")
        ax.plot([e],[i],"o",ms=4.2,mfc="#257de0" if rej else "#ffffff",mec="#257de0",mew=1)
        ax.text(101,i,f"{e:.1f}",ha="right",va="center",fontsize=6.5,color=INK) if False else None
    ax.axvline(0,color=INK,lw=0.5); ax.set_yticks(range(len(T))); ax.set_yticklabels([names[r["test"]] for r in T],fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Estimate with 95% interval (percentage points)",fontsize=7); ax.set_xlim(-8,100); ax.tick_params(length=2,width=0.5)
    ax.xaxis.grid(True,color="#e4e4e4",lw=0.4); ax.set_axisbelow(True)
    for s in("top","right"): ax.spines[s].set_visible(False)
    ax.plot([],[],"o",ms=4.2,mfc="#257de0",mec="#257de0",label="rejected after Holm's correction"); ax.plot([],[],"o",ms=4.2,mfc="#ffffff",mec="#257de0",label="not rejected")
    ax.legend(loc="lower right",frameon=False,fontsize=6.5,handletextpad=0.3)
    fig.savefig("fig_tests.pdf"); fig.savefig("fig_tests.png",dpi=220); plt.close(fig)
print("matrix size (in):",heatmap()); print("convergence:",convergence()); intervals()
