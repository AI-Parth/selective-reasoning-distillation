"""paper/tables/fork_repair.tex from results/students/fork_eval.json + each student's train_log.json."""
import json
import math
import os

S = "results/students"
NAMES = {"base": "Base 0.6B", "c0_all": "C0 all tokens", "c1_errwin": "C1 error windows",
         "c1_randwin": "C1 random windows", "c1_errwin256": "C1 error windows (256)",
         "c1_randwin256": "C1 random windows (256)", "n1_cfflip": "N1 flip forks", "n1_cfnoflip": "N1 non-flip forks",
         "c2_loop": "C2 loop (LoRA)", "c2_loop_r0": "C2 loop (tied, no LoRA)",
         "c0_r32_e3": "C0, rank 32, 3 epochs",
         "c0mix_r32_e3": r"C0, rank 32, 3 ep., +MATH$^\dagger$"}


def acc(e2e, k):
    r = e2e.get(k)
    if not r:
        return "-- & --"
    return f"{100 * r['gsm8k']['acc']:.1f} & {100 * r['math500_l1-3']['acc']:.1f}"


def main():
    ev = json.load(open(f"{S}/fork_eval.json"))
    e2e = {}
    if os.path.exists("results/students_eval/students/summary.json"):
        e2e = json.load(open("results/students_eval/students/summary.json"))["results"]
        if os.path.exists("results/students_eval2/students/summary.json"):
            e2e.update(json.load(open("results/students_eval2/students/summary.json"))["results"])
        for extra in ("results/students_eval3/students/summary.json",):
            if os.path.exists(extra):
                e2e.update(json.load(open(extra))["results"])
        e2e["base"] = e2e.pop("base_qwen3-0.6b", None)
    d1 = "results/d1/analysis.json"  # D1 greedy (same vLLM protocol) for the adapter it evaluated
    if os.path.exists(d1):
        A = json.load(open(d1))
        g = A["configs"]["greedy"]
        e2e.setdefault(A["adapter"], {ds: {"acc": g[ds]["acc"]} for ds in g if isinstance(g[ds], dict) and "acc" in g[ds]})
    mix = f"{S}/c0mix_r32_e3/fork_eval_fp16.json"  # fp16 on Kaggle T4 (c0_r32_e3 reproduces its bf16 value there)
    if os.path.exists(mix):
        ev["c0mix_r32_e3"] = json.load(open(mix))["c0mix_r32_e3"]
    lines = []
    for k in NAMES:
        if k not in ev:
            continue
        e = ev[k]
        tl = f"{S}/{k}/train_log.json"
        ntok, val = "--", "--"
        if os.path.exists(tl):
            L = json.load(open(tl))
            ntok = f"{L.get('n_supervised_tokens', 0):,}".replace(",", "{,}")
            if L.get("val"):
                val = f"{L['val'][-1]['top1_agree']:.3f}"
        else:
            val = "0.891" if k == "base" else "--"
        se = 1.96 * math.sqrt(e["fix_flip"] * (1 - e["fix_flip"]) / e["n_flip"])
        lines.append(f"{NAMES[k]} & {ntok} & {100 * e['fix_flip']:.1f}$\\pm${100 * se:.1f} & "
                     f"{100 * e['fix_noflip']:.1f} & {100 * e['keep_agree']:.1f} & {val} & {acc(e2e, k)} \\\\")
    with open("paper/tables/fork_repair.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
                "& & \\multicolumn{4}{c}{Teacher-forced (split B)} & \\multicolumn{2}{c}{Greedy acc. (\\%)} \\\\\n"
                "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n"
                "Student & KD tokens & Fix flip (\\%) & Fix non-flip (\\%) & Keep (\\%) & Val agree & GSM8K & MATH \\\\\n"
                "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
