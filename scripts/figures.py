"""Render photographs, plots and LaTeX rows directly from the saved experiment."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

figs = Path("report/figures")
figs.mkdir(exist_ok=True, parents=True)
navy, blue, rust, slate = "#1B365D", "#1E6B9B", "#B84A27", "#5A6B7C"
plt.rcParams.update({"font.size":10, "text.color":"#1A1A1A", "axes.labelcolor":"#1A1A1A",
                     "xtick.color":"#333333", "ytick.color":"#333333", "axes.edgecolor":"#888888",
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.grid":True, "axes.axisbelow":True, "grid.color":"#E0E4E8",
                     "pdf.fonttype":42})

def finish(fig, name):
    fig.savefig(figs/(name+".pdf"), bbox_inches="tight", pad_inches=.035, dpi=250)
    plt.close(fig)

def photo(name, source, target, preview_w=512):
    a_im = Image.open(source)
    b_im = Image.open(target)
    a = np.asarray(a_im)
    if a.ndim == 3:
        r,g,b = a.astype(np.uint32).transpose(2,0,1)
        a = ((77*r + 150*g + 29*b) >> 8).astype(np.uint8)
    b = np.asarray(b_im)
    # Downsample display only for very large images so PDF stays compact; histograms use full pixels
    if a.shape[1] > preview_w:
        h_disp = int(round(a.shape[0] * preview_w / a.shape[1]))
        a_disp = np.asarray(Image.fromarray(a).resize((preview_w, h_disp), Image.Resampling.BILINEAR))
        b_disp = np.asarray(Image.fromarray(b).resize((preview_w, h_disp), Image.Resampling.BILINEAR))
    else:
        a_disp, b_disp = a, b
    fig, axes = plt.subplots(2,2,figsize=(7.6,4.05),gridspec_kw={"height_ratios":[2.4,1]})
    fig.subplots_adjust(left=.075,right=.985,top=.93,bottom=.085,wspace=.2,hspace=.12)
    ymax = 0
    for i,(full,disp,color,label) in enumerate([(a,a_disp,navy,"Grayscale input"),(b,b_disp,blue,"Equalized output")]):
        ax = axes[0,i]
        ax.imshow(disp,cmap="gray",vmin=0,vmax=255,interpolation="none")
        ax.axis("off")
        ax.set_title(label, color=color, fontsize=11, weight="bold",pad=5)
        freq = np.bincount(full.ravel(),minlength=256)/full.size
        ymax = max(ymax,max(freq))
        ax = axes[1,i]
        ax.vlines(np.arange(256),0,freq,linewidth=.85,color=color)
        ax.set_xlim(-2,257)
        ax.set_xticks([0,64,128,192,255])
        ax.grid(axis="x",visible=False)
        ax.tick_params(labelsize=9,length=2)
        print(name, label, "levels", np.count_nonzero(freq), "5th and 95th", np.percentile(full,[5,95]))
    dec = 1 if ymax < 0.025 else 0
    for ax in axes[1]:
        ax.set_ylim(0,ymax*1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1, dec))
    finish(fig,name)

photo("moon","images/moon.pgm","results/moon_equalized.png")
photo("astronaut","images/astronaut.png","results/astronaut_equalized.png")
photo("hubble","images/hubble_2048.pgm","results/hubble_equalized.png")
photo("coffee","images/coffee_4096.pgm","results/coffee_equalized.png")

log = Path("results/matrix.txt").read_text().strip().split("\n\n")
(figs/"terminal.txt").write_text(log[-1]+"\n")

with open("results/medians.csv",newline="") as f:
    rows = list(csv.DictReader(f))
db = {(d["image"],d["mode"],int(d["workers"]),d["schedule"]):d for d in rows}
widths = [256, 1024, 2048, 4096, 8000]
ps = [1, 2, 4, 8, 16]

def get_img(img,m,p,key,sch="static"):
    return float(db[img,m,p,sch if m=="omp" else "-"][key])

def get(w,m,p,key,sch="static"):
    return get_img(f"camera_{w}.pgm",m,p,key,sch)

def output(name,lines):
    (figs/(name+".tex")).write_text("\n".join(" & ".join(line)+r" \\" for line in lines)+"\n")

# Camera resolution scaling tables
for key in ["kernel","total"]:
    lines = []
    for m,title in [("seq","Sequential"),("omp","OpenMP"),("mpi","MPI")]:
        for p in ([1] if m=="seq" else ps):
            lines.append([title if p==1 else "",str(p)]+
                         [f"{get(w,m,p,key+'_ms'):.3f}" for w in widths])
    output(key,lines)

# Multi-dataset comparison tables (5 distinct datasets)
datasets = [
    ("moon.pgm", "Moon"),
    ("astronaut.png", "Astronaut"),
    ("hubble_2048.pgm", "Hubble"),
    ("coffee_4096.pgm", "Coffee"),
    ("camera_8000.pgm", "Camera 8K"),
]
for key, fname in [("kernel_ms", "datasets_kernel"), ("total_ms", "datasets_total")]:
    lines = []
    for m,title in [("seq","Sequential"),("omp","OpenMP"),("mpi","MPI")]:
        for p in ([1] if m=="seq" else ps):
            lines.append([title if p==1 else "",str(p)]+
                         [f"{get_img(img,m,p,key):.3f}" for img,_ in datasets])
    output(fname, lines)

# Multi-dataset speedup summary table
spd_lines = []
for m,title in [("omp","OpenMP"),("mpi","MPI")]:
    for p in ps:
        spd_lines.append([title if p==1 else "", str(p)] +
                         [f"{get_img(img,m,p,'kernel_speedup'):.2f}$\\times$" for img,_ in datasets])
output("datasets_speedup", spd_lines)

output("schedules",[["Static" if i==0 else "Dynamic"]+
       [f"{get(w,'omp',8,'kernel_ms',s):.4f}" for w in widths]
       for i,s in enumerate(["static","dynamic,4096"])])
output("speed",[[name if p==1 else "",str(p)]+[f"{get(8000,m,p,key):.2f}" for key in
       ["kernel_speedup","kernel_eff_pct","total_speedup","total_eff_pct","io_ms"]]
       for m,name in [("omp","OpenMP"),("mpi","MPI")] for p in ps])
output("phases",[[str(p)]+[f"{get(8000,'mpi',p,key+'_ms'):.3f}" for key in
       ["local","bcast","scatter","allreduce","gather","comm","kernel"] ] for p in ps])

# Plot 1: Camera execution time vs width
x = np.arange(len(widths))
series = [("seq","Sequential",navy,"s"),("omp","OpenMP",blue,"o"),("mpi","MPI",rust,"^")]
fig,axes = plt.subplots(1,2,figsize=(8,2.8))
for ax,key,title in zip(axes,["kernel_ms","total_ms"],["Processing (ms)","Read to write (ms)"]):
    for m,label,c,marker in series:
        ax.plot(x,[get(w,m,1 if m=="seq" else 8,key) for w in widths],
                marker=marker,label=label,color=c,lw=1.9,ms=5)
    ax.set_yscale("log")
    ax.set_xticks(x,widths,fontsize=9)
    ax.set_xlabel("Width (pixels)")
    ax.set_title(title,loc="left",fontsize=11,color=navy,weight="bold")
    ax.grid(axis="x",visible=False)
    if key=="total_ms":
        ax.set_yticks([5,10,20,50,100,200],labels=[5,10,20,50,100,200])
fig.subplots_adjust(wspace=.26)
axes[0].legend(loc="upper left",frameon=False,fontsize=9)
finish(fig,"times")

# Plot 2: Multi-dataset speedup comparison
fig,axes = plt.subplots(1,2,figsize=(8.2,3.05))
dx = np.arange(len(datasets))
dlabels = ["Moon\n(0.26M)", "Astronaut\n(0.26M)", "Hubble\n(3.66M)", "Coffee\n(11.2M)", "Camera\n(64.0M)"]
ax = axes[0]
wbar = 0.2
for i,(m,p,lbl,c) in enumerate([
    ("omp", 8, "OpenMP (8T)", blue),
    ("omp", 16, "OpenMP (16T)", navy),
    ("mpi", 4, "MPI (4P)", "#D97B48"),
    ("mpi", 8, "MPI (8P)", rust),
]):
    vals = [get_img(img,m,p,"kernel_speedup") for img,_ in datasets]
    ax.bar(dx + (i-1.5)*wbar, vals, wbar*0.92, label=lbl, color=c)
ax.axhline(1.0, color="#666666", ls=":", lw=1)
ax.set_xticks(dx, dlabels, fontsize=8)
ax.set_ylabel("Processing speedup ($S_p$)")
ax.set_title("Speedup across datasets", loc="left", fontsize=10.5, color=navy, weight="bold")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

ax = axes[1]
px = np.arange(len(ps))
for img,lbl,ls,marker in [
    ("camera_8000.pgm", "Camera 8000²", "-", "o"),
    ("coffee_4096.pgm", "Coffee 4096×2731", "--", "s"),
    ("hubble_2048.pgm", "Hubble 2048×1785", ":", "^"),
]:
    ax.plot(px, [get_img(img,"omp",p,"kernel_speedup") for p in ps],
            color=blue, ls=ls, marker=marker, lw=1.8, ms=4.5, label="OMP " + lbl)
    ax.plot(px, [get_img(img,"mpi",p,"kernel_speedup") for p in ps],
            color=rust, ls=ls, marker=marker, lw=1.6, ms=4.5, markerfacecolor="white", label="MPI " + lbl)
ax.axhline(1.0, color="#666666", ls=":", lw=1)
ax.set_xticks(px, ps)
ax.set_xlabel("Threads / Processes ($p$)")
ax.set_ylabel("Processing speedup ($S_p$)")
ax.set_ylim(bottom=0)
ax.set_title("Worker scaling by dataset", loc="left", fontsize=10.5, color=navy, weight="bold")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=1)
fig.subplots_adjust(wspace=.28)
finish(fig,"datasets_cmp")

# Plot 3: Speedup & efficiency (Camera)
fig,axes = plt.subplots(1,2,figsize=(8,3))
for ax,key,title in zip(axes,["kernel_speedup","kernel_eff_pct"],["Speedup","Efficiency (%)"]):
    for m,label,c,marker in series[1:]:
        for w,ls in [(8000,"-"),(2048,"--")]:
            ax.plot(x,[get(w,m,p,key) for p in ps],marker=marker,label=label+"  "+str(w),
                    color=c,lw=2,ls=ls,ms=5,markerfacecolor=c if w==8000 else "white")
    ax.axhline(1 if key=="kernel_speedup" else 100, color=navy,ls=":",lw=1)
    ax.set_xticks(x,ps)
    ax.set_xlabel("Workers")
    ax.set_ylim(bottom=0)
    ax.set_title(title,loc="left",fontsize=11,color=navy,weight="bold")
fig.subplots_adjust(wspace=.24)
axes[0].legend(ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(1.1,-.25),fontsize=9)
finish(fig,"scaling")

# Plot 4: MPI phase breakdown
with open("results/trials.csv",newline="") as f:
    trials=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(7.8,2.5))
for i,(key,title,c) in enumerate([("local_ms","Local work",blue),("comm_ms","Collectives",rust),
                                  ("kernel_ms","Full processing",navy)]):
    vals=[get(8000,"mpi",p,key) for p in ps]
    ax.bar(x+(i-1)*.25,vals,.23,label=title,color=c)
ax.set_xticks(x,ps)
ax.set_xlabel("MPI processes")
ax.set_ylabel("Rank 0 time (ms)")
ax.legend(frameon=False,ncol=3,fontsize=9,loc="upper right")
ax.grid(axis="x",visible=False)
finish(fig,"mpi")

# Plot 5: OpenMP trial spread
fig,ax=plt.subplots(figsize=(7.8,2.45))
for i,(key,title,c) in enumerate([("kernel_ms","Processing",blue),("write_ms","Write",rust)]):
    for j,p in enumerate(ps):
        times=[float(r[key]) for r in trials if r["image"]=="camera_8000.pgm" and r["mode"]=="omp" and r["schedule"]=="static"
               and int(r["workers"])==p]
        off=j+(i-.5)*.32
        ax.scatter(off+np.linspace(-.09,.09,len(times)),times,color=c,s=16,alpha=.68,
                   label=title if j==0 else None)
        ax.hlines(np.median(times),off-.13,off+.13,color=navy,lw=1.8)
ax.set_xticks(x,ps)
ax.set_xlabel("OpenMP threads")
ax.set_ylabel("Time (ms)")
ax.set_ylim(bottom=0)
ax.grid(axis="x",visible=False)
ax.legend(frameon=False,loc="upper left",ncol=2,fontsize=9)
finish(fig,"spread")
