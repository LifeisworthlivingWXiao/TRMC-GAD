"""Render six evidence-linked figures in vector PDF and 300 DPI PNG."""
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.audit_paper_numbers import ASSETS, NUMBERS, PAPER
from scripts.phase2a_baselines import BASELINES, TRACKS
from scripts.phase2a_evaluation import validation_context
from scripts.phase2a_source import V1_BASE, V1_PROJECT, load_json
from scripts.evaluate_cp02 import sha256
from src.utils.atomic_state import write_json

COLORS = ("#0072B2","#D55E00","#009E73","#CC79A7","#56B4E9","#A66F00","#222222")
STYLES = ("-","--","-.",":","-","--","-.")
V1_VALIDATION = V1_BASE / "phase2_val_ablation"
COHORTS = (
    (TRACKS[0],"val","Reddit"), (TRACKS[1],"val","Bitcoin-OTC"),
    (TRACKS[2],"uniform","UCI · Uniform"), (TRACKS[2],"source_matched","UCI · Source-Matched"),
)


def placeholders(ax):
    ax.text(.5,.5,"Pending measured results",ha="center",va="center",transform=ax.transAxes,color="#686868")


def publish_framework(dest):
    source = PAPER / "assets" / "framework_slide2"
    receipt = load_json(source.with_suffix(".json"))
    files = {}
    for ext in (".pdf", ".png"):
        original = source.with_suffix(ext)
        digest = sha256(original)
        if digest != receipt["sha256"][original.name]:
            raise ValueError(f"PowerPoint framework asset hash mismatch: {original}")
        target = dest / f"fig1_framework_overview{ext}"
        copyfile(original, target)
        files[target.name] = digest
    return files, receipt


def curves(index):
    fig, axes = plt.subplots(2,4,figsize=(12,5.35),sharex="row")
    fig.subplots_adjust(left=.065, right=.99, bottom=.095, top=.83, hspace=.54, wspace=.38)
    for j,(task,variant,title) in enumerate(COHORTS):
        any_data = False
        for i,model in enumerate(("M4",*BASELINES)):
            p = V1_VALIDATION / task / "seed42" / model / "curves.npz"
            if (task,model) not in index or not p.exists():
                continue
            with np.load(p,allow_pickle=False) as d:
                axes[0,j].plot(d[variant+"_fpr"],d[variant+"_tpr"],ls=STYLES[i],color=COLORS[i],label=model,lw=1.3)
                axes[1,j].plot(d[variant+"_recall"],d[variant+"_precision"],ls=STYLES[i],color=COLORS[i],lw=1.15)
            any_data = True
        axes[0,j].plot([0,1],[0,1],color="#808080",linestyle=":",lw=.75)
        axes[0,j].set(title=title,xlabel="False positive rate",xlim=(0,1),ylim=(0,1))
        axes[1,j].set(xlabel="Recall",xlim=(0,1),ylim=(0,1))
        if not any_data: placeholders(axes[1,j])
    axes[0,0].set_ylabel("True positive rate")
    axes[1,0].set_ylabel("Precision")
    handles = {}
    for ax in axes[0]:
        for line,label in zip(*ax.get_legend_handles_labels()):
            if not label.startswith("_"): handles[label] = line
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="upper center",
                   bbox_to_anchor=(.5,.98), ncols=7, frameon=False)
    return fig


def ablation(index):
    fig, axes = plt.subplots(1,4,figsize=(12,3.55),sharey=True)
    fig.subplots_adjust(left=.065, right=.99, bottom=.12, top=.79, wspace=.28)
    families = ("auroc","warm_auroc","cold_auroc")
    for ax,(task,variant,title) in zip(axes,COHORTS):
        x = np.arange(5)
        for i,(metric,label) in enumerate(zip(families,("Overall","Warm","Cold"))):
            values = []
            for mode in ("M0","M1","M2","M3","M4"):
                value = index.get((task,mode),{}).get("metrics",{}).get(variant,{}).get(metric)
                values.append(np.nan if value is None else value)
            ax.bar(x+(i-1)*.25,values,width=.24,label=label,color=COLORS[i],edgecolor="#333333",linewidth=.35,hatch=("", "//", "..")[i])
        ax.axhline(.5,color="#666666",ls=":",lw=.6)
        ax.set(title=title,xticks=x,xticklabels=["M0","M1","M2","M3","M4"],ylim=(0,1))
    axes[0].set_ylabel("Validation AUROC")
    handles,labels=axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5,.98), ncols=3, frameon=False)
    return fig


def shortcut(registry):
    fig, axes = plt.subplots(1,3,figsize=(10,3.15),layout="constrained")
    facts=registry["facts"]
    groups=("Real","Uniform","Matched")
    positions=np.arange(3)
    for ax,stat,y in zip(axes,("Count","Gap"),("Median prior incidents","Median seconds since prior incident")):
        for i,(endpoint,style) in enumerate((("Source","o"),("Destination","s"))):
            data=[facts["UCI"+g+endpoint+stat] for g in groups]
            if stat=="Gap":
                ax.scatter(positions+(i-.5)*.21,data,color=COLORS[i],marker=style,label=endpoint)
            else:
                ax.bar(positions+(i-.5)*.34,data,width=.3,color=COLORS[i],hatch=("", "//")[i],label=endpoint)
        ax.set_xticks(positions,groups,rotation=15)
        ax.set_ylabel(y)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False)
    right=axes[2]
    ticks=(.01,.05,.10)
    for i,(variant,suffix) in enumerate((("uniform","Uniform"),("source_matched","Matched"))):
        values={r["ratio"]:r["metrics"][variant]["auroc"] for r in registry["sensitivity"] if r["family"]=="injection_rate"}
        if .05 not in values and facts.get("UCIM4"+suffix+"AUC") is not None:
            values[.05]=facts["UCIM4"+suffix+"AUC"]
        if values:
            right.plot(ticks,[values.get(x,np.nan) for x in ticks],ls=STYLES[i],marker=("o","s")[i],color=COLORS[i],label=variant)
    if not right.lines:
        placeholders(right)
    else:
        right.legend(frameon=False)
        if not registry["sensitivity"]:
            right.text(.05,.06,"Other rates pending",transform=right.transAxes,color="#686868")
    right.set(xlabel="Injected fraction",ylabel="Val AUROC",ylim=(0,1),xticks=ticks,xticklabels=("1%","5%","10%"))
    return fig


def sensitivity(registry):
    fig, axes = plt.subplots(1,3,figsize=(11,3.25),layout="constrained")
    for ax, family, xkey, ykey, title in zip(
        axes,("windows","blocks","temperature_mask"),("med_window","block_rows","temperature"),
        ("alpha_short","neighbors","mask_ratio"),("Window span","Block size and fanout","Temperature and masking")
    ):
        rows=[r for r in registry["sensitivity"] if r["family"]==family]
        ax.set(title=title,xlabel=xkey.replace("_"," "),ylabel="Val AUROC (matched)",ylim=(0,1))
        if not rows:
            placeholders(ax)
            continue
        for i,v in enumerate(sorted({r["config"][ykey] for r in rows})):
            points=sorted((r["config"][xkey],r["metrics"]["source_matched"]["auroc"]) for r in rows if r["config"][ykey]==v)
            ax.plot(*(zip(*points)),color=COLORS[i],ls=STYLES[i],marker="o",label=f"{ykey}={v}")
        ax.legend(frameon=False)
    return fig


def resources(index):
    fig, axes = plt.subplots(1,3,figsize=(11.1,4.15))
    fig.subplots_adjust(left=.068, right=.985, bottom=.25, top=.86, wspace=.44)
    bins=np.linspace(0,1,22)
    for i,task in enumerate(TRACKS):
        rec=index.get((task,"M4"))
        if not rec: continue
        fp=V1_PROJECT / rec["scores"]
        if sha256(fp)!=rec["scores_sha256"]: raise ValueError(f"Unfrozen reliability input {fp}")
        rows=pd.read_parquet(fp,columns=["event_id","r_it"]).set_index("event_id")
        keys,n,_,source,dest=validation_context(task,outcomes=False)
        v=keys.iloc[n:]
        warm=(v.user_id.map(source).fillna(0).to_numpy()>=2)&(v.item_id.map(dest).fillna(0).to_numpy()>=2)
        val=rows.loc[v.event_id,"r_it"].to_numpy()
        for k,(mask,label) in enumerate(((warm,"Warm"),(~warm,"Cold"))):
            if mask.any():
                axes[k].hist(val[mask],bins=bins,density=True,histtype="step",color=COLORS[i],ls=STYLES[i],label=task.split("_")[0])
            axes[k].set(title=label,xlabel="Reliability",ylabel="Density")
    for ax in axes[:2]:
        if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False)
        else: placeholders(ax)
    methods = ("因果频次", "M0", "M1", "M2", "M3", "M4", *BASELINES)
    markers = dict(zip(methods, (".", "o", "v", "s", "D", "*", "x", "P", "^", "d", ">", "<")))
    ax = axes[2]
    used = set()
    for i, task in enumerate(TRACKS):
        points = [(method, row) for (track, method), row in index.items() if track == task
                  and row.get("seconds") and row.get("peak_vram_allocated_gib") is not None]
        if not points:
            continue
        x = np.asarray([row["seconds"] for _, row in points])
        y = np.asarray([row["peak_vram_allocated_gib"] for _, row in points])
        keep = [j for j in range(len(x)) if not np.any((x<=x[j]) & (y<=y[j]) & ((x<x[j]) | (y<y[j])))]
        order = sorted(keep, key=lambda j: x[j])
        ax.plot(x[order], y[order], color=COLORS[i], ls=STYLES[i], lw=1, alpha=.7)
        for j, (method, _) in enumerate(points):
            used.add(method)
            ax.scatter(x[j], y[j], color=COLORS[i], marker=markers[method], s=84 if method=="M4" else 24,
                       zorder=5 if method=="M4" else 3)
            if method == "M4":
                arrows = {"arrowstyle": "-", "color": COLORS[i], "lw": .65, "shrinkB": 5} if i == 2 else None
                ax.annotate("M4", (x[j], y[j]), xytext=((-7,6),(6,6),(10,-24))[i], textcoords="offset points",
                            ha="right" if i==0 else "left", fontsize=7, color=COLORS[i], weight="bold",
                            arrowprops=arrows)
    ax.set(xlabel="Wall time (s, log scale)", ylabel="Peak allocated VRAM (GiB)", xscale="log")
    ax.margins(x=.13, y=.15)
    if used:
        handles = [Line2D([], [], color="#333333", marker=markers[m], markersize=7 if m=="M4" else 5,
                          linestyle="None", label="Causal frequency" if m=="因果频次" else m)
                   for m in methods if m in used]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.035), ncols=6, frameon=False)
    else:
        placeholders(ax)
    return fig


def verify_label_placement(name, fig):
    if name not in ("fig2_roc_pr_curves", "fig3_ablation_warm_cold", "fig6_reliability_efficiency"):
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    titles = [ax.title.get_window_extent(renderer) for ax in fig.axes if ax.get_title()]
    top = max(box.y1 for box in titles)
    if top >= fig.bbox.y1 - 3:
        raise ValueError(f"Clipped panel title in {name}")
    if name.startswith(("fig2", "fig3")) and fig.legends:
        legend = fig.legends[0].get_window_extent(renderer)
        if legend.y0 <= top + 3 or legend.y1 >= fig.bbox.y1:
            raise ValueError(f"Legend overlaps panels or is clipped in {name}")


def generate():
    registry=load_json(NUMBERS)
    index={(row["task"],row["model"]):row for row in registry["validation"]}
    dest=ASSETS/"figures"
    dest.mkdir(parents=True,exist_ok=True)
    items=[
        ("fig2_roc_pr_curves",lambda:curves(index)),
        ("fig3_ablation_warm_cold",lambda:ablation(index)),
        ("fig4_uci_shortcut_and_injection",lambda:shortcut(registry)),
        ("fig5_hyperparam_sensitivity",lambda:sensitivity(registry)),
        ("fig6_reliability_efficiency",lambda:resources(index)),
    ]
    provenance, framework_source = publish_framework(dest)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"savefig.dpi":300}):
        for name,func in items:
            fig=func()
            verify_label_placement(name, fig)
            for ext in ("pdf","png"):
                p=dest/f"{name}.{ext}"
                fig.savefig(p,dpi=300)
                provenance[p.name]=sha256(p)
            plt.close(fig)
    write_json(dest/"manifest.json",{"registry_sha256":sha256(NUMBERS),"split":"validation",
                  "dpi_png":300,"figures":provenance,"framework_source":framework_source})


if __name__=="__main__":
    generate()
