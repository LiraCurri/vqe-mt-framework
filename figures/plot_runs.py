"""Figure of the supplement on single programs along a run (fig_runs): energy and parity along complete runs, S1 at
4 qubits. Reads symmetry_traces.csv and optimizer_traces.csv, written by extract_symmetry_traces.py and
extract_optimizer_traces.py from the stored records.

    python plot_runs.py
"""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                   # figures are written next to this script
import csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","TeX Gyre Termes","Liberation Serif","DejaVu Serif"],
                     "mathtext.fontset":"stix","font.size":7.5,"pdf.fonttype":42,"axes.linewidth":0.5})
INK="#191919"; MUTED="#666666"; BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; VIOLET="#6a4ce2"
R=list(csv.DictReader(open(HERE/"symmetry_traces.csv")))
def s(cell,run,key,design="optimizer-shared"):
    x=[r for r in R if (r["cell"],r["design"],r["run"])==(cell,design,run)]
    return [int(r["iteration_to"]) for r in x],[float(r[key]) for r in x]
def band(ax,cell,run,col,color):
    x,lo=s(cell,run,col+"_p10"); _,hi=s(cell,run,col+"_p90"); ax.fill_between(x,lo,hi,color=color,alpha=0.18,lw=0)
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.16,1.9)); fig.subplots_adjust(left=0.062,right=0.925,top=0.87,bottom=0.21,wspace=0.44)
# (a) energy without noise: an optimizer fault
O=list(csv.DictReader(open(HERE/"optimizer_traces.csv")))
def so(run,key,design="optimizer-shared"):
    x=[r for r in O if (r["cell"],r["design"],r["run"])==("shots",design,run)]
    return [int(r["iteration_to"]) for r in x],[float(r[key]) for r in x]
x,lo=so("O2","energy_p10"); _,hi=so("O2","energy_p90"); a.fill_between(x,lo,hi,color=ORANGE,alpha=0.18,lw=0)
band(a,"shots","R0","energy",INK)
x,y=s("shots","R0","energy_mean"); a.plot(x,y,color=INK,lw=1.7)
x,y2=so("O2","energy_mean"); a.plot(x,y2,color=ORANGE,lw=1.5)
a.axhline(-4.758770,color=MUTED,lw=0.5,ls=(0,(1,2))); a.text(1500,-4.83,"$E_0$",fontsize=6.5,color=MUTED,va="top",ha="right")
a.annotate("fault-free",xy=(120,-4.6),xytext=(210,-3.75),fontsize=7,color=INK,va="center",ha="left",arrowprops=dict(arrowstyle="-",color=MUTED,lw=0.5,shrinkA=1,shrinkB=1)); a.text(62,-3.2,"O2",fontsize=7,color=INK,va="center")
a.set_ylabel("Reported energy"); a.set_title("(a) Energy, without noise",fontsize=7.5,loc="left",pad=3); a.set_ylim(-5.0,-1.8); a.set_yticks([-4.5,-3.5,-2.5])
# (b) parity without noise
band(b,"shots","A2","symmetry",BLUE)
x,y=s("shots","R0","symmetry_mean"); b.plot(x,y,color=INK,lw=1.7)
x,y=s("shots","A2","symmetry_mean"); b.plot(x,y,color=BLUE,lw=1.5)
b.text(13,1.004,"fault-free (exactly $+1$)",fontsize=7,color=INK,va="bottom"); b.text(34,0.948,"A2",fontsize=7,color=INK,va="center")
b.set_ylim(0.9,1.013); b.set_yticks([0.90,0.95,1.00]); b.set_ylabel("Reported parity"); b.set_title("(b) Parity, without noise",fontsize=7.5,loc="left",pad=3)
# (c) parity under noise
for run,color in(("R0",INK),("C1",AQUA),("A6",VIOLET)): band(c,"noisy-N1",run,"symmetry",color)
x,y=s("noisy-N1","R0","symmetry_mean"); c.plot(x,y,color=INK,lw=1.7)
x,y=s("noisy-N1","C1","symmetry_mean"); c.plot(x,y,color=AQUA,lw=1.2,ls=(0,(4,2)))
x,y=s("noisy-N1","A6","symmetry_mean"); c.plot(x,y,color=VIOLET,lw=1.5)
c.text(1750,0.8032,"A6",fontsize=7,color=INK,va="center"); c.text(1750,0.7868,"fault-free,\nC1",fontsize=7,color=INK,va="center",linespacing=0.95)
c.set_ylim(0.772,0.815); c.set_yticks([0.78,0.79,0.80,0.81]); c.set_ylabel("Reported parity"); c.set_title("(c) Parity, under noise (N1)",fontsize=7.5,loc="left",pad=3)
for ax in(a,b,c):
    ax.set_xscale("log"); ax.set_xlim(10,1600); ax.set_xticks([10,30,100,300,1000]); ax.set_xticklabels(["10","30","100","300","1000"]); ax.minorticks_off()
    ax.set_xlabel("Iterations"); ax.tick_params(length=2,width=0.5); ax.yaxis.grid(True,color="#e9e9e9",lw=0.4); ax.set_axisbelow(True)
    for sp in("top","right"): ax.spines[sp].set_visible(False)
fig.savefig("fig_runs.pdf"); fig.savefig("fig_runs.png",dpi=200)
import statistics
for run in("R0","C1","A6","A8"):
    print(run,"noisy parity, mean over the run: %.4f"%statistics.mean(s("noisy-N1",run,"symmetry_mean")[1]))
