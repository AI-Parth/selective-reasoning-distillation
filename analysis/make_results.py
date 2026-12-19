"""Turn Kaggle outputs into paper tables (LaTeX) and figures (PDF+PNG).

Expected layout (created by `kaggle kernels output <kernel> -p results/<name>`):
  results/baselines/results/summary.json        (01)
  results/scoring/rollouts/summary.json         (03)
  results/probes/probes/results.json            (04)
  results/branch/branch/results.json            (05)
  results/fixes/branch/results.json             (05b: G5 gate, F3 radius, F4 steering, N3 merge, F6; merged into 05)
Missing inputs are skipped, so this can run after each stage.
Usage: python analysis/make_results.py   (from D:\\Research)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
TAB = os.environ.get("TABLES_DIR", os.path.join(ROOT, "paper", "tables"))
FIG = os.environ.get("FIGS_DIR", os.path.join(ROOT, "paper", "figs"))
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

DS = [("gsm8k", "GSM8K"), ("math500_l1-3", "MATH-500 L1--3")]
# Fixed entity -> color/marker (validated palette; markers are the secondary encoding).
STYLE = {
    "SC": ("#257de0", "o", "Self-consistency"),
    "G0": ("#666666", "P", "Random gate"),
    "G1": ("#f47230", "s", "Entropy gate"),
    "G2": ("#f2a600", "v", "Outcome probe"),
    "G3s": ("#00b894", "^", "Disagreement probe"),
    "G3d": ("#ee7fac", "<", "Disagreement probe (dis)"),
    "G4": ("#008a17", "D", "Consequential probe"),
    "Gstar": ("#6a4ce2", "*", "Oracle teacher gate"),
    # G5 is entropy x position (logistic on entropy features): same hue family as G1, distinct marker
    "G5": ("#f47230", "X", "Entropy x position gate"),
}
INK, INK2 = "#191919", "#666666"


def load(*parts):
    p = os.path.join(R, *parts)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def f(x, nd=3):
    return "--" if x is None or x != x else f"{x:.{nd}f}"


def write(name, text):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote", name)


# ------------------------------------------------------------------ T1 baselines
def table_baselines(b):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & GSM8K acc & tokens & MATH L1--3 acc & tokens \\", r"\midrule"]
    for name, s in b["models"].items():
        g, m = s["by_ds"].get("gsm8k", {}), s["by_ds"].get("math500_l1-3", {})
        lines.append(f"{name} & {f(g.get('acc'))} & {g.get('mean_tokens', '--')} & "
                     f"{f(m.get('acc'))} & {m.get('mean_tokens', '--')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("baselines.tex", "\n".join(lines))


# ------------------------------------------------------------------ T2 premises
def table_premises(scoring, probes):
    rows = []
    if scoring and "premises" in scoring:
        p = scoring["premises"]
        rows += [("Teacher top-1 $\\neq$ student token (all rollouts)", p.get("disagree_rate")),
                 ("Teacher top-1 in student top-3 $\\mid$ disagree", p.get("teacher_top1_in_student_top3 | disagree")),
                 ("Teacher top-1 in student top-5 $\\mid$ disagree", p.get("teacher_top1_in_student_top5 | disagree"))]
    if probes:
        p = probes["premises"]
        rows += [("Strong-disagreement rate (held-out)", p.get("P3_strong_rate")),
                 ("Strong disagreements at entropy $<0.1$", p.get("P1_strong_share_entropy<0.1")),
                 ("Strong disagreements at entropy $<0.3$", p.get("P1_strong_share_entropy<0.3")),
                 ("All tokens at entropy $<0.1$", p.get("eval_token_share_entropy<0.1")),
                 ("Counterfactual flip rate", p.get("cf_flip_rate"))]
    if rows:
        write("premises.tex", "\n".join([r"\begin{tabular}{lc}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
                                        + [f"{k} & {f(v)} \\\\" for k, v in rows] + [r"\bottomrule", r"\end{tabular}"]))


# ------------------------------------------------------------------ T3 gate quality
def table_gates(probes):
    for target, gates in probes["gates"].items():
        lines = [r"\begin{tabular}{lccccc}", r"\toprule",
                 r"Gate & AUROC & AUROC (ent.$<0.1$) & P@5\% & R@10\% & R$_{\text{low-ent}}$@10\% \\", r"\midrule"]
        for g, m in gates.items():
            lines.append(f"{g.replace('_', ' ')} & {f(m['auroc'])} & {f(m['auroc_lowent'])} & "
                         f"{f(m['@5%']['precision'])} & {f(m['@10%']['recall'])} & "
                         f"{f(m.get('recall_lowent_pos@10%'))} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(f"gates_{target}.tex", "\n".join(lines))
    # answer-flipping tokens: hidden-state probes vs teacher-free controls (entropy, position, LR on both)
    cc = os.path.join(R, "probes", "probes", "cf_control.json")
    cw = os.path.join(R, "probes", "probes", "cf_probe_within.json")
    if os.path.exists(cc) and "cf_in_wrong_rollouts" in probes["gates"]:
        c = json.load(open(cc))
        w = json.load(open(cw)).get("B", {}) if os.path.exists(cw) else {}
        g = probes["gates"]["cf_in_wrong_rollouts"]
        wc = c.get("within_candidates_eval", {})
        rows = [("G1 entropy", g["G1_entropy"]["auroc"], g["G1_entropy"]["@5%"]["recall"],
                 g["G1_entropy"]["@10%"]["recall"], wc.get("auroc_entropy")),
                ("Position (earlier first)", c["neg_position"]["auroc"], c["neg_position"]["recall@5%"],
                 c["neg_position"]["recall@10%"], wc.get("auroc_neg_position")),
                ("G3 disagreement probe", g["G3_disagree_probe(strong)"]["auroc"],
                 g["G3_disagree_probe(strong)"]["@5%"]["recall"], g["G3_disagree_probe(strong)"]["@10%"]["recall"],
                 w.get("auroc_probe_strong")),
                ("G4 consequential probe", g["G4_consequential_probe"]["auroc"],
                 g["G4_consequential_probe"]["@5%"]["recall"], g["G4_consequential_probe"]["@10%"]["recall"],
                 w.get("auroc_probe_cf")),
                ("G5 LR(entropy, position)", c["LR[entropy+maxprob+pos]"]["auroc"],
                 c["LR[entropy+maxprob+pos]"]["recall@5%"], c["LR[entropy+maxprob+pos]"]["recall@10%"], None)]
        lines = [r"\begin{tabular}{lcccc}", r"\toprule",
                 r"Gate & AUROC & R@5\% & R@10\% & AUROC within tested \\", r"\midrule"]
        lines += [f"{n} & {f(a)} & {f(r5)} & {f(r10)} & {f(wi)} \\\\" for n, a, r5, r10, wi in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
        write("gates_cf_controls.tex", "\n".join(lines))


# ------------------------------------------------------------------ R2: accuracy vs compute
def parse_cfg(name):
    parts = name.split("|")
    return {"fix": parts[0], "gate": parts[1] if len(parts) > 1 else None, "rest": parts[2:]}


def figure_tradeoff(br, base, d1=None):
    cfgs = br["configs"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (ds, title) in zip(axes, DS):
        if ds not in cfgs.get("greedy", {}):
            continue
        g0 = cfgs["greedy"][ds]
        # self-consistency curve (greedy as the N=1 point)
        xs, ys = [0.0], [g0["acc"]]
        for n in (2, 4, 8, 16):
            c = cfgs.get(f"SC_n{n}", {}).get(ds)
            if c:
                xs.append(c["extra_tokens"])
                ys.append(c["acc"])
        col, mk, lab = STYLE["SC"]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, label=lab, zorder=2)
        ax.annotate("N=16", (xs[-1], ys[-1]), textcoords="offset points", xytext=(-8, -15), fontsize=8, color=INK2)
        # gated fixes as points (one round, q=0.05, probe selector; F1 hollow)
        seen = set()
        for name, c in cfgs.items():
            pc = parse_cfg(name)
            if pc["fix"] not in ("F1", "F2", "F6") or ds not in c or pc["gate"] not in STYLE:
                continue
            if pc["fix"] == "F6":  # full-length forced top-3 branches: half-filled marker
                col, mk, lab = STYLE[pc["gate"]]
                ax.plot(c[ds]["extra_tokens"], c[ds]["acc"], ls="none", marker=mk, ms=10, fillstyle="left",
                        color=col, markerfacecoloralt="white", markeredgecolor=col, mew=2, zorder=4,
                        label=None if pc["gate"] in seen else lab)
                seen.add(pc["gate"])
                continue
            knn = "knn" in pc["rest"]
            if pc["fix"] == "F2" and not (("R1" in pc["rest"]) and ("probe" in pc["rest"] or knn)
                                          and "merge" not in pc["rest"]
                                          and ("q0.05" in pc["rest"] or pc["gate"] == "Gstar")):
                continue
            col, mk, lab = STYLE[pc["gate"]]
            hollow = pc["fix"] == "F1"
            face = "white" if hollow else (col + "55" if knn else col)  # light fill = exception memory (F3)
            ax.scatter(c[ds]["extra_tokens"], c[ds]["acc"], s=70, marker=mk, zorder=3,
                       facecolors=face, edgecolors=col, linewidths=2,
                       label=None if pc["gate"] in seen else lab)
            seen.add(pc["gate"])
        # distilled student (D1): its own SC curve (dashed) and entropy-gated F1 at K=2/4/8 (hollow, dotted)
        if d1 and ds in d1["configs"].get("greedy", {}):
            dc = d1["configs"]
            xs, ys = [0.0], [dc["greedy"][ds]["acc"]]
            for n in (2, 4, 8, 16):
                if ds in dc.get(f"SC_n{n}", {}):
                    xs.append(dc[f"SC_n{n}"][ds]["extra_tokens"]); ys.append(dc[f"SC_n{n}"][ds]["acc"])
            ax.plot(xs, ys, color=STYLE["SC"][0], lw=2, ls="--", marker="o", ms=8, mfc="white", mew=2,
                    label="Self-consistency, distilled student", zorder=2)
            fx = [(dc[f"F1|G1|q0.05|K{k}"][ds]["extra_tokens"], dc[f"F1|G1|q0.05|K{k}"][ds]["acc"])
                  for k in (2, 4, 8) if ds in dc.get(f"F1|G1|q0.05|K{k}", {})]
            if fx:
                ax.plot(*zip(*fx), color=STYLE["G1"][0], lw=1, ls=":", marker="s", ms=8, mfc="white", mew=2,
                        label="Entropy-gated F1 (K=2,4,8), distilled", zorder=3)
        # reference models from baselines (dashed lines, labeled directly)
        if base:
            for mname, tag in (("qwen3-8b", "8B greedy"), ("qwen3-1.7b", "1.7B fp16"), ("qwen3-1.7b-nf4", "1.7B 4-bit"),
                               ("qwen3-4b-nf4", "4B 4-bit")):
                s = base["models"].get(mname, {}).get("by_ds", {}).get(ds)
                if s:
                    ax.axhline(s["acc"], color=INK2, lw=1, ls="--", zorder=1)
                    ax.text(ax.get_xlim()[1], s["acc"], f" {tag}", va="center", ha="left", fontsize=8, color=INK2)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel("Extra generated tokens per problem", color=INK2)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("Accuracy", color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.22))
    fig.text(0.5, -0.27, "Filled = top-3 micro-branching (F2); light = exception memory (F3); "
                         "hollow = gated sample-and-vote (F1); half = full-length top-3 branches (F6)",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"tradeoff.{ext}"), bbox_inches="tight", dpi=200)
    print("wrote tradeoff.pdf/png")


def table_configs(br):
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Config & GSM8K & +tok & fired & MATH & +tok & fired \\", r"\midrule"]
    for name, c in br["configs"].items():
        g, m = c.get("gsm8k", {}), c.get("math500_l1-3", {})
        lines.append(f"{name.replace('|', ' / ').replace('_', ' ')} & {f(g.get('acc'))} & {g.get('extra_tokens', '--')} & "
                     f"{f(g.get('fire_rate'), 2)} & {f(m.get('acc'))} & {m.get('extra_tokens', '--')} & "
                     f"{f(m.get('fire_rate'), 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("configs.tex", "\n".join(lines))


def main():
    base = load("baselines", "results", "summary.json")
    # 4-bit rivals run locally (vLLM 0.35 on Kaggle dropped bitsandbytes); merge them into the baseline set
    qdir = os.path.join(R, "quant_local")
    if base and os.path.isdir(qdir):
        for fn in sorted(os.listdir(qdir)):
            if fn.endswith(".summary.json"):
                s = json.load(open(os.path.join(qdir, fn), encoding="utf-8"))
                base["models"][s["model"]] = s
    scoring = load("scoring", "rollouts", "summary.json")
    probes = load("probes", "probes", "results.json")
    br = load("branch", "branch", "results.json")
    br5b = load("fixes", "branch", "results.json")
    if br and br5b:  # 05b reuses 05's rollouts: greedy/SC rows are identical, so add only its new configs
        for k, v in br5b["configs"].items():
            if k in br["configs"]:
                assert br["configs"][k].get("gsm8k") == v.get("gsm8k"), f"05/05b mismatch on {k}"
            else:
                br["configs"][k] = v
    if base:
        table_baselines(base)
    table_premises(scoring, probes)
    if probes:
        table_gates(probes)
    if br:
        table_configs(br)
        figure_tradeoff(br, base, load("d1", "d1", "results.json"))
    print("inputs:", {k: v is not None for k, v in
                      dict(baselines=base, scoring=scoring, probes=probes, branch=br).items()})


if __name__ == "__main__":
    main()
