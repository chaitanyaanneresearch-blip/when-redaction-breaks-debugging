"""Draw the Appendix B chart (first LLM-judge run vs the feature probe) from the values reported in Appendix B."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
BLUE, INK, MUTED, GRID, PAPER, GREY = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a9a8a3"
views = ["Full", "Typed placeholder", "Numbered placeholder", "Field hash, trace key", "Metadata only"]
llm = [100, 74.3, 100, 97.1, 42.9]; probe = [100, 74.3, 100, 100, 47.1]
fig, ax = plt.subplots(figsize=(7.4, 3.6), facecolor=PAPER); ax.set_facecolor(PAPER)
y = np.arange(len(views))[::-1]; h = 0.36
for off, vals, col, lab in ((h / 2, llm, BLUE, "Claude Sonnet 5.5"), (-h / 2, probe, GREY, "Feature probe")):
    ax.barh(y + off, vals, h * 0.92, color=col, label=lab, zorder=3)
    for yy, v in zip(y + off, vals): ax.text(v + 1, yy, f"{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_yticks(y, views); ax.set_xlim(0, 112); ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0, colors=MUTED, labelsize=9); ax.set_xlabel("failed traces localized (%), same 70 faulty traces in every view", color=INK, fontsize=9)
ax.set_title("An LLM debugger and the probe lose the same failures", loc="left", color=INK, fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
fig.tight_layout(); fig.savefig("paper/arxiv/figures/figB1_llm_vs_probe.png", dpi=200, bbox_inches="tight", facecolor=PAPER)
