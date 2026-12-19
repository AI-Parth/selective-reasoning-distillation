"""Shortest-correct self-training data (N19): grade the student's own samples on training problems and write the
kept ones as a rollout dir in train_lora.py's format, with a one-hot "teacher" (top-5 = the sampled token with
log-prob 0, rest -1e4), so the KD loss reduces to cross-entropy on the student's own correct solution.

Selection per problem (from k samples): drop wrong and length-truncated samples; keep the shortest correct one;
if at most 2 of the k were correct (a hard problem) keep every correct one (at most 2). Problems with no correct
sample are skipped (the teacher-KD anchor still covers them).

Input: samples.jsonl rows {id, ds, answer, prompt_ids, outs: [{ids, text, finish}]}
Usage: python local_runs/rft_select.py <samples.jsonl> <out_dir> <branch.py dir>
"""
import json
import os
import sys

import numpy as np


def main(src, out, branch_dir):
    sys.path.insert(0, branch_dir)
    import branch as B
    rows, stats = [], {"problems": 0, "with_correct": 0, "kept": 0, "hard": 0, "samples": 0, "correct": 0,
                       "trunc": 0, "len_kept": 0, "len_all_correct": 0}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        stats["problems"] += 1
        ok = []
        for o in r["outs"]:
            stats["samples"] += 1
            stats["trunc"] += o["finish"] != "stop"
            if o["finish"] == "stop" and B.grade(r["answer"], o["text"]):
                ok.append(o)
        stats["correct"] += len(ok)
        if not ok:
            continue
        stats["with_correct"] += 1
        stats["len_all_correct"] += sum(len(o["ids"]) for o in ok) / len(ok)
        ok.sort(key=lambda o: len(o["ids"]))
        hard = len(ok) <= 2 and len(r["outs"]) >= 4
        stats["hard"] += hard
        keep = ok[:2] if hard else ok[:1]
        for o in keep:
            rows.append({"id": r["id"], "ds": r.get("ds"), "prompt_ids": r["prompt_ids"], "gen_ids": o["ids"],
                         "split": "A", "sample": "rft", "correct": True, "hard": hard})
        stats["len_kept"] += len(keep[0]["ids"])
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/student.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    lens = np.array([len(x["gen_ids"]) for x in rows], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    toks = np.concatenate([np.array(x["gen_ids"], dtype=np.int64) for x in rows]) if rows else np.zeros(0, np.int64)
    np.savez(f"{out}/student_lp.npz", offsets=off)
    top_ids = np.repeat(toks[:, None], 5, 1).astype(np.int32)
    top_lps = np.full((len(toks), 5), -1e4, np.float32)
    top_lps[:, 0] = 0.0
    np.savez(f"{out}/teacher_lp.npz", top_ids=top_ids, top_lps=top_lps, tok_lp=np.zeros(len(toks), np.float32))
    stats["kept"] = len(rows)
    stats["tokens"] = int(off[-1])
    w = max(stats["with_correct"], 1)
    stats["mean_len_kept"] = round(stats["len_kept"] / w, 1)
    stats["mean_len_correct"] = round(stats["len_all_correct"] / w, 1)
    stats["acc_sample"] = round(stats["correct"] / max(stats["samples"], 1), 4)
    stats["trunc_rate"] = round(stats["trunc"] / max(stats["samples"], 1), 4)
    del stats["len_kept"], stats["len_all_correct"]
    json.dump(stats, open(f"{out}/select_stats.json", "w"), indent=1)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
