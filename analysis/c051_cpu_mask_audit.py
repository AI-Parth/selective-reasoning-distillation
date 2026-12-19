"""C051 + C052 CPU Mask & Cohort Preflight Audit on the frozen 2,013-trace Qwen3-0.6B archive.
Verifies exact C051 expected mask statistics (A GlobalFull, B GlobalWindow, C WindowTop64, D Fixed64)
and verifies Reserve56 == Strong8 bit-for-bit on all 1,950 common Qwen windows.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROLL_DIR = Path(r"D:\Research\kaggle\parthasati12_rollouts_ds\gsm8k")
OUT_PATH = Path(r"D:\Research\results\icml_v6\C051_global_vs_span\c051_cpu_mask_audit.json")
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)


def main():
    rows = [json.loads(l) for l in (ROLL_DIR / "student.jsonl").open(encoding="utf-8")]
    off = np.load(ROLL_DIR / "student_lp.npz")["offsets"]
    tok_lp = np.load(ROLL_DIR / "teacher_lp.npz")["tok_lp"]

    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        st = np.flatnonzero(tok_lp[a:b] < LOG_STRONG)
        if len(st) and L - int(st[0]) >= 256:
            elig.append((i, int(st[0]), L, a, b))

    n_elig = len(elig)
    n_probs = len({rows[i]["id"] for i, *_ in elig})
    BUDGET = n_elig * 64
    print(f"Eligible traces: {n_elig}, unique problems: {n_probs}, total budget: {BUDGET}")

    # Deterministic tie-breaking: sort by (tok_lp ascending [highest surprise first], trace_idx ascending, pos ascending)
    # A: GlobalFull (all emitted positions across the 2,013 eligible traces)
    full_lp, full_ti, full_pos, full_in_win = [], [], [], []
    win_lp, win_ti, win_pos = [], [], []
    for k, (i, p0, L, a, b) in enumerate(elig):
        lp_tr = tok_lp[a:b].astype(np.float64)
        pos_arr = np.arange(L, dtype=np.int32)
        in_w = (pos_arr >= p0) & (pos_arr < p0 + 256)
        full_lp.append(lp_tr)
        full_ti.append(np.full(L, k, dtype=np.int32))
        full_pos.append(pos_arr)
        full_in_win.append(in_w)

        win_lp.append(lp_tr[p0 : p0 + 256])
        win_ti.append(np.full(256, k, dtype=np.int32))
        win_pos.append(np.arange(p0, p0 + 256, dtype=np.int32))

    full_lp = np.concatenate(full_lp)
    full_ti = np.concatenate(full_ti)
    full_pos = np.concatenate(full_pos)
    full_in_win = np.concatenate(full_in_win)

    # lexsort sorts by last key first -> (full_pos, full_ti, full_lp)
    ord_A = np.lexsort((full_pos, full_ti, full_lp))
    sel_A = ord_A[:BUDGET]
    cutoff_A = float(full_lp[sel_A[-1]])
    ties_A_eq = int((full_lp == cutoff_A).sum())
    ties_A_in = int((full_lp[sel_A] == cutoff_A).sum())
    counts_A = np.bincount(full_ti[sel_A], minlength=n_elig)
    outside_A = int((~full_in_win[sel_A]).sum())
    al_A = 100.0 * float((full_lp[sel_A] >= LOG_ALIGNED).mean())

    win_lp = np.concatenate(win_lp)
    win_ti = np.concatenate(win_ti)
    win_pos = np.concatenate(win_pos)
    ord_B = np.lexsort((win_pos, win_ti, win_lp))
    sel_B = ord_B[:BUDGET]
    cutoff_B = float(win_lp[sel_B[-1]])
    ties_B_eq = int((win_lp == cutoff_B).sum())
    ties_B_in = int((win_lp[sel_B] == cutoff_B).sum())
    counts_B = np.bincount(win_ti[sel_B], minlength=n_elig)
    al_B = 100.0 * float((win_lp[sel_B] >= LOG_ALIGNED).mean())

    # Build sets of (k, pos) for B and C to check exact overlap
    set_B = set(zip(win_ti[sel_B].tolist(), win_pos[sel_B].tolist()))
    set_C = set()
    c_al_cnt, d_al_cnt = 0, 0
    for k, (i, p0, L, a, b) in enumerate(elig):
        w = tok_lp[a + p0 : a + p0 + 256].astype(np.float64)
        top64 = np.argsort(w, kind="stable")[:64]
        for p in top64:
            set_C.add((k, p0 + int(p)))
        c_al_cnt += int((w[top64] >= LOG_ALIGNED).sum())
        d_al_cnt += int((w[:64] >= LOG_ALIGNED).sum())

    overlap_BC = len(set_B & set_C)
    al_C = 100.0 * c_al_cnt / BUDGET
    al_D = 100.0 * d_al_cnt / BUDGET

    # Check Reserve56 == Strong8 on all 1,950 common C026 windows
    n_c026, n_exact_match = 0, 0
    for i, p0, L, a, b in elig:
        w = tok_lp[a + p0 : a + p0 + 256].astype(np.float64)
        al = np.flatnonzero(w >= LOG_ALIGNED)
        st = np.flatnonzero(w < LOG_STRONG)
        md = np.flatnonzero((w >= LOG_STRONG) & (w < LOG_ALIGNED))
        if len(st) >= 8 and len(md) >= 8 and len(al) >= 64:
            n_c026 += 1
            base56 = set(int(al[int(ii)]) for ii in np.rint(np.linspace(0, len(al) - 1, 56)).astype(int))
            # Reserve56 fills remaining 8 by global ascending tok_lp (highest surprise)
            r56 = set(base56)
            for p in np.argsort(w, kind="stable"):
                if len(r56) == 64:
                    break
                r56.add(int(p))
            # Strong8 fills remaining 8 by top-8 strong
            s8 = set(base56) | set(int(st[idx]) for idx in np.argsort(w[st], kind="stable")[:8])
            if r56 == s8:
                n_exact_match += 1

    res = {
        "n_eligible_traces": n_elig,
        "n_unique_problems": n_probs,
        "budget_per_epoch": BUDGET,
        "A_GlobalFull": {
            "outside_window_labels": outside_A,
            "per_trace_min": int(counts_A.min()),
            "per_trace_median": float(np.median(counts_A)),
            "per_trace_max": int(counts_A.max()),
            "zero_label_traces": int((counts_A == 0).sum()),
            "aligned_pct": round(al_A, 2),
            "cutoff_tok_lp": cutoff_A,
            "ties_at_cutoff_total": ties_A_eq,
            "ties_selected": ties_A_in,
        },
        "B_GlobalWindow": {
            "outside_window_labels": 0,
            "per_trace_min": int(counts_B.min()),
            "per_trace_median": float(np.median(counts_B)),
            "per_trace_max": int(counts_B.max()),
            "zero_label_traces": int((counts_B == 0).sum()),
            "aligned_pct": round(al_B, 2),
            "cutoff_tok_lp": cutoff_B,
            "ties_at_cutoff_total": ties_B_eq,
            "ties_selected": ties_B_in,
        },
        "C_WindowTop64": {
            "per_trace_exact": 64,
            "aligned_pct": round(al_C, 2),
            "overlap_with_B": overlap_BC,
        },
        "D_Fixed64": {
            "per_trace_exact": 64,
            "aligned_pct": round(al_D, 2),
        },
        "C052_Reserve56_vs_Strong8_check": {
            "n_common_c026_windows": n_c026,
            "n_identical_masks": n_exact_match,
            "all_identical": (n_c026 == n_exact_match),
        },
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
