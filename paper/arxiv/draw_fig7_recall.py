"""Figure 7: derived-token gain against detector recall, from real_agent/identity_v6_recall.csv (recall_sweep_v6.py).
Same palette and style as redraw_fig2.py. Run from the project root."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, "real_agent")
from identity_report_v4 import wilson
BLUE, ORANGE, AQUA, INK, MUTED, GRID, PAPER = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax, ylabel, xlabel, title):
    ax.set_facecolor(PAPER); ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0); ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_ylabel(ylabel, color=INK, fontsize=9); ax.set_xlabel(xlabel, color=INK, fontsize=9); ax.set_title(title, loc="left", color=INK, fontsize=10)


d = pd.read_csv("real_agent/identity_v6_recall.csv")
x = d.recall * 100
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), facecolor=PAPER)
for col, name, c, off in (("derived_named", "Numbered + derived tokens", BLUE, 0.6), ("numbered_named", "Numbered placeholders", AQUA, -0.6)):
    k, n = d[col], d.n
    lo = [100 * wilson(a, b)[0] for a, b in zip(k, n)]; hi = [100 * wilson(a, b)[1] for a, b in zip(k, n)]
    y = 100 * k / n
    ax[0].errorbar(x + off, y, yerr=[y - lo, [h - v for h, v in zip(hi, y)]], fmt="-o", color=c, lw=2, ms=6, capsize=3, elinewidth=1, label=name)
ax[0].axhline(100 * 35 / 79, color=MUTED, ls="--", lw=1.2); ax[0].text(51, 100 * 35 / 79 + 1.2, "full traces (35/79)", color=MUTED, fontsize=8)
style(ax[0], "identity mistakes named (% of 79)", "detector recall for emails, phones and ids (%)", "Derived tokens help only with a high-recall detector")
ax[0].set_ylim(0, 60); ax[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
ax[1].plot(x, 100 * d.readable_ids / d.ids_total, "-o", color=ORANGE, lw=2, ms=6, label="full emails, phones and ids readable")
ax[1].plot(x, 100 * d.writer_phone_readable / 158, "--o", color=MUTED, lw=1.6, ms=5, label="traces with the writer's full phone readable")
style(ax[1], "% readable in the numbered view", "detector recall for emails, phones and ids (%)", "Below that, the numbered view 'works' through leaks")
ax[1].set_ylim(0, 50); ax[1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
fig.tight_layout(); fig.savefig("paper/arxiv/figures/fig7_recall_sweep.png", dpi=200, bbox_inches="tight", facecolor=PAPER)
print("wrote paper/arxiv/figures/fig7_recall_sweep.png")
