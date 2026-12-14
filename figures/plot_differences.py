"""Fig. 3 of the paper (fig_differences): difference between a run and the trusted run of the same starting point
along the optimization, S1 at 4 qubits, shot-based mode, optimizer-shared design. Reads pair_differences.csv,
written by extract_pair_differences.py from the stored records.

    python plot_differences.py
"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                   # figures are written next to this script
import csv, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","TeX Gyre Termes","Liberation Serif","DejaVu Serif"],
                     "mathtext.fontset":"stix","font.size":7.5,"pdf.fonttype":42,"axes.linewidth":0.5})
INK="#191919"; MUTED="#666666"
C={"O1":"#257de0","O2":"#f47230","O6":"#00b894","O3":"#6a4ce2","A8":"#d6409f","A2":"#257de0","M4":"#f47230","A1":"#6a4ce2"}
P=list(csv.DictReader(open(HERE/"pair_differences.csv")))
g=collections.defaultdict(list)
for r in P: g[(r["cell"],r["design"],r["run"])].append(r)
def col(run,key,cell="shots",design="optimizer-shared"):
    rows=g[(cell,design,run)]; return [int(r["iteration_to"]) for r in rows],[float(r[key]) for r in rows]
fig,(a,b)=plt.subplots(1,2,figsize=(7.16,1.72)); fig.subplots_adjust(left=0.07,right=0.985,top=0.885,bottom=0.23,wspace=0.22)
# (a) energy
x,hi=col("R0","energy_abs_p95"); a.fill_between(x,[1e-3]*len(x),hi,color="#d9d9d9",lw=0)
x,med=col("R0","energy_abs_p50"); a.plot(x,med,color=MUTED,lw=1.0,ls=(0,(4,2)))
for run,lw in(("A4",1.1),("O4",1.1)):
    x,y=col(run,"energy_abs_p50"); a.plot(x,y,color=INK,lw=lw,ls=(0,(1,1.5)) if run=="O4" else "-")
for run in("O6","O1","O2","A8","O3"):
    x,y=col(run,"energy_abs_p50"); a.plot(x,y,color=C[run],lw=1.6)
a.set_yscale("log"); a.set_ylim(0.03,12); a.set_yticks([0.1,1,10]); a.set_yticklabels(["0.1","1","10"])
for t,xy in(("O3",(330,5.0)),("O2",(34,1.35)),("O1",(260,0.235)),("A8",(900,0.3)),("O6",(21,0.37)),("A4, O4",(300,0.04))):
    a.text(xy[0],xy[1],t,fontsize=7,color=INK,va="center",ha="left")
a.text(11.5,0.036,"valid pairs: below this level in 95% of the pairs",fontsize=6.5,color=MUTED,va="bottom")
a.set_ylabel("Energy difference"); a.set_title("(a) Energy",fontsize=7.5,loc="left",pad=3)
# (b) parity
for run in("A1","M4","A2"):
    x,y=col(run,"symmetry_abs_mean"); b.plot(x,y,color=C[run],lw=1.6)
b.set_yscale("log"); b.set_ylim(1e-4,5); b.set_yticks([1e-4,1e-3,1e-2,1e-1,1]); b.set_yticklabels(["0.0001","0.001","0.01","0.1","1"])
for t,xy in(("A1",(300,0.95)),("M4",(60,0.33)),("A2",(60,0.0135))):
    b.text(xy[0],xy[1],t,fontsize=7,color=INK,va="center",ha="left")
b.text(11.5,1.25e-4,"valid pairs: exactly 0 at every iteration",fontsize=6.5,color=MUTED,va="bottom")
b.set_ylabel("Parity difference"); b.set_title("(b) Parity",fontsize=7.5,loc="left",pad=3)
for ax in(a,b):
    ax.set_xscale("log"); ax.set_xlim(10,1600); ax.set_xticks([10,30,100,300,1000]); ax.set_xticklabels(["10","30","100","300","1000"]); ax.minorticks_off()
    ax.set_xlabel("Iterations"); ax.tick_params(length=2,width=0.5); ax.yaxis.grid(True,color="#ececec",lw=0.4); ax.set_axisbelow(True)
    for sp in("top","right"): ax.spines[sp].set_visible(False)
fig.savefig("fig_differences.pdf"); fig.savefig("fig_differences.png",dpi=200)
for run in("R0","A4","O4","O6","O1","O2","A8","O3"):
    x,y=col(run,"energy_abs_p50"); print(run,[round(y[i],3) for i in (0,5,20,79)]+([round(y[159],3)] if len(y)>100 else []))
print("R0 p95",[round(v,3) for i,v in enumerate(col("R0","energy_abs_p95")[1]) if i in(0,5,20,79,159)])
