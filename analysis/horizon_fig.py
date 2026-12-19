"""Decision-horizon figure from results/horizon/{horizon.json, long.json}: flip AUROC vs tokens after the fork.
k <= 32: all 9,442 tested forks (2,349 test). k >= 64 and end-of-solution: 800-fork subset with full continuations."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

h = json.load(open("results/horizon/horizon.json"))
lg = json.load(open("results/horizon/long.json"))
END = 700  # x position used for "end of solution"
fig, ax = plt.subplots(figsize=(4.6, 2.9))
x = [r["k"] for r in h["rows"]]
xl = [r["k"] if r["k"] != "end" else END for r in lg["rows"]]
series = [("lexical", "lexical_vllm", "lexical re-convergence", "#b5651d"),
          ("h_sub_L20", "h_L20_vllm", "hidden state (L20)", "#1f5fa8")]
for short, long_, label, col in series:
    m = [r[short][0] for r in h["rows"]]
    ax.fill_between(x, [r[short][1] for r in h["rows"]], [r[short][2] for r in h["rows"]], color=col, alpha=0.12, lw=0)
    ax.plot(x, m, marker="o", ms=4, lw=2, color=col, label=label)
    ax.plot([x[-1]] + xl, [m[-1]] + [r[long_] for r in lg["rows"]], marker="o", ms=4, lw=2, ls="--", color=col,
            markerfacecolor="white")
m = [r["entropy"][0] for r in h["rows"]]
ax.plot(x, m, marker="o", ms=4, lw=2, color="#7a7a7a", label="window entropy")
ax.axhline(0.5, color="#bbbbbb", lw=1, ls=":")
ax.set_xscale("symlog", linthresh=1)
ticks = [0, 1, 4, 16, 64, 256, END]
ax.set_xticks(ticks)
ax.set_xticklabels([str(t) for t in ticks[:-1]] + ["end"])
ax.set_xlim(-0.2, END * 1.3)
ax.set_xlabel("tokens after the fork, $k$")
ax.set_ylabel("flip AUROC (held-out)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig("paper/figs/horizon.pdf")
fig.savefig("results/horizon/horizon.png", dpi=150)
print("ok")
