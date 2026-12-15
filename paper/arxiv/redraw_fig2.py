"""Redraw Figure 2 from build/sensitivity_*.csv with one shared legend under the panels (same data and style as the notebook)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, AQUA, INK, MUTED, GRID, PAPER = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SHORT = {"pseudo_trace": "Pseudonym (per-trace key)", "pseudo_trace_raw": "Pseudonym (raw string)",
         "placeholder_numbered": "Numbered placeholder", "placeholder": "Typed placeholder"}
def style(ax, ylabel, xlabel, title):
    ax.set_facecolor(PAPER); ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0); ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_ylabel(ylabel, color=INK, fontsize=9); ax.set_xlabel(xlabel, color=INK, fontsize=9); ax.set_title(title, loc="left", color=INK, fontsize=10)
case = pd.read_csv("build/sensitivity_case.csv"); miss = pd.read_csv("build/sensitivity_miss.csv")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3), facecolor=PAPER)
for v, col in (("pseudo_trace", BLUE), ("pseudo_trace_raw", ORANGE)):
    d = case[case.view == v]; ax[0].plot(d.SURFACE_VARIANT * 100, d.false_alarm * 100, "-o", color=col, lw=2, ms=6, label=SHORT[v])
style(ax[0], "false alarms on correct traces (%)", "ids and emails written in another case (%)", "Hashing raw strings raises false alarms")
ax[0].set_ylim(0, max(15, case.false_alarm.max() * 110)); ax[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")
for prop, ls in ((True, "-"), (False, "--")):
    for v, col, z in (("pseudo_trace", BLUE, 3), ("placeholder_numbered", AQUA, 2), ("placeholder", ORANGE, 2)):
        d = miss[(miss.view == v) & (miss.PROPAGATE == prop)]
        # per-trace pseudonyms and numbered placeholders give identical results; draw the pseudonym line thinner on top so both stay visible
        kw = dict(lw=1.2, ms=3.5) if v == "pseudo_trace" else dict(lw=2.4, ms=6)
        for a, y in ((ax[1], d.localized), (ax[2], d.false_alarm)):
            a.plot(d.ID_MENTION_MISS * 100, y * 100, ls, marker="o", color=col, zorder=z, **kw)
style(ax[1], "failures localized (%)", "mentions the detector misses (%)", "Consistent tokens need a consistent detector"); ax[1].set_ylim(40, 104)
style(ax[2], "false alarms on correct traces (%)", "mentions the detector misses (%)", "Missed mentions look like faults")
h = [Line2D([], [], color=c, lw=2, marker="o", ms=5) for c in (BLUE, AQUA, ORANGE)] + \
    [Line2D([], [], color=MUTED, lw=2, ls="-"), Line2D([], [], color=MUTED, lw=2, ls="--")]
fig.legend(h, [SHORT["pseudo_trace"], SHORT["placeholder_numbered"], SHORT["placeholder"], "propagated to every mention", "not propagated"],
           loc="lower center", ncol=5, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.67, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("paper/arxiv/figures/fig2_sensitivity.png", dpi=200, bbox_inches="tight", facecolor=PAPER)
