"""CPU feasibility & balance audit for C010 (E22: Selection vs. Target Source)."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)

ROLL = Path(r"D:\Research\results\scoring\rollouts")
OUT_JSON = Path(r"D:\Research\results\icml_v2\audit_2026_12_15\e22_mask_audit.json")


def get_eligible(rows, off, lp):
    elig = []
    for i, r in enumerate(rows):
        if r["split"] != "A" or r["correct"]:
            continue
        a, b = int(off[i]), int(off[i + 1])
        L = b - a
        strong = np.flatnonzero(lp[a:b] < LOG_STRONG)
        if not len(strong) or L - int(strong[0]) < 256:
            continue
        elig.append((i, int(strong[0]), L, a, b))
    return elig


def det_rng(tag: str, row_idx: int, seed: int = 0) -> np.random.Generator:
    h = hashlib.sha256(f"{tag}|{row_idx}|{seed}".encode("utf-8")).digest()
    s = int.from_bytes(h[:8], "little")
    return np.random.default_rng(s)


def c006_cov50_positions(lp_256: np.ndarray):
    nll_256 = -lp_256
    ord_pool = np.flatnonzero(lp_256 >= LOG_ALIGNED)
    sel = set()
    idxs = np.rint(np.linspace(0, len(ord_pool) - 1, 32)).astype(int)
    for ii in idxs:
        sel.add(int(ord_pool[int(ii)]))
    hi_order = np.argsort(-nll_256, kind="stable")
    for p in hi_order:
        if len(sel) == 64:
            break
        sel.add(int(p))
    return sorted(sel)


def build_e22_masks(elig, lp, policy: str, seed: int = 0):
    """Hold 32 highest-NLL core positions fixed; choose 32 additional distinct positions."""
    masks = []
    core_list = []
    extra_list = []
    shortages = 0
    mid_pool_sizes = []
    aligned_pool_sizes = []
    core_aligned_overlap = 0

    for i, p0, L, a, b in elig:
        lp_256 = lp[a + p0 : a + p0 + 256].astype(np.float64)
        nll_256 = -lp_256
        # Fixed 32 highest-NLL core positions
        hi_order = np.argsort(-nll_256, kind="stable")
        core = sorted(int(x) for x in hi_order[:32])
        core_set = set(core)
        core_aligned_overlap += int(sum(1 for c in core if lp_256[c] >= LOG_ALIGNED))

        rem = np.array([p for p in range(256) if p not in core_set], dtype=int)
        rem_lp = lp_256[rem]
        rem_nll = -rem_lp

        aligned_rem = rem[rem_lp >= LOG_ALIGNED]
        mid_rem = rem[(rem_lp >= LOG_STRONG) & (rem_lp < LOG_ALIGNED)]
        aligned_pool_sizes.append(len(aligned_rem))
        mid_pool_sizes.append(len(mid_rem))

        if policy == "aligned_teacher" or policy == "aligned_parent":
            if len(aligned_rem) >= 32:
                idxs = np.rint(np.linspace(0, len(aligned_rem) - 1, 32)).astype(int)
                extra = [int(aligned_rem[int(ii)]) for ii in idxs]
            else:
                shortages += 1
                extra = [int(x) for x in aligned_rem]
                low_order = rem[np.argsort(rem_nll, kind="stable")]
                s_ex = set(extra)
                for p in low_order:
                    if len(extra) == 32:
                        break
                    if int(p) not in s_ex:
                        extra.append(int(p))
                        s_ex.add(int(p))
        elif policy == "random_uniform":
            rng = det_rng("e22_rand_unif", i, seed)
            extra = [int(x) for x in rng.choice(rem, size=32, replace=False)]
        elif policy == "random_posmatched":
            # Match 8-bin (32-tok wide) position histogram of aligned_teacher
            idxs = np.rint(np.linspace(0, len(aligned_rem) - 1, 32)).astype(int)
            ref = [int(aligned_rem[int(ii)]) for ii in idxs]
            bin_counts = np.bincount([p // 32 for p in ref], minlength=8)
            rng = det_rng("e22_rand_pos", i, seed)
            extra = []
            chosen = set()
            for b_id in range(8):
                need = int(bin_counts[b_id])
                if need == 0:
                    continue
                cand = [int(p) for p in rem if (p // 32) == b_id]
                if len(cand) >= need:
                    pick = rng.choice(cand, size=need, replace=False)
                    for x in pick:
                        extra.append(int(x)); chosen.add(int(x))
                else:
                    shortages += 1
                    for x in cand:
                        extra.append(int(x)); chosen.add(int(x))
            if len(extra) < 32:
                leftover = [int(p) for p in rem if int(p) not in chosen]
                pick = rng.choice(leftover, size=32 - len(extra), replace=False)
                for x in pick:
                    extra.append(int(x)); chosen.add(int(x))
        elif policy == "middle_nll_band":
            # Explicit band 0.1 <= p_T < 0.5, fallback to highest-NLL remaining below core
            if len(mid_rem) >= 32:
                idxs = np.rint(np.linspace(0, len(mid_rem) - 1, 32)).astype(int)
                extra = [int(mid_rem[int(ii)]) for ii in idxs]
            else:
                shortages += 1
                extra = [int(x) for x in mid_rem]
                s_ex = set(extra)
                # Fallback: closest remaining NLL to band center (i.e., highest NLL in remaining, since core took top 32)
                rem_hi = rem[np.argsort(-rem_nll, kind="stable")]
                for p in rem_hi:
                    if len(extra) == 32:
                        break
                    if int(p) not in s_ex:
                        extra.append(int(p))
                        s_ex.add(int(p))
        elif policy == "middle_nll_rank":
            # Deterministic rank-band: positions ranked 32..95 by descending NLL (i.e. next 64 highest NLL after core),
            # uniformly spaced in position order! Always >= 64 candidates, zero shortages!
            rem_hi = rem[np.argsort(-rem_nll, kind="stable")][:64]
            rem_hi_sorted = np.sort(rem_hi)
            idxs = np.rint(np.linspace(0, len(rem_hi_sorted) - 1, 32)).astype(int)
            extra = [int(rem_hi_sorted[int(ii)]) for ii in idxs]
        else:
            raise ValueError(policy)

        extra = sorted(extra)
        assert len(extra) == 32 and len(set(extra)) == 32
        assert len(core_set.intersection(extra)) == 0
        full = sorted(core + extra)
        assert len(full) == 64
        masks.append((i, p0, L, a, b, full))
        core_list.append(core)
        extra_list.append(extra)

    return masks, core_list, extra_list, {
        "shortages": shortages,
        "core_aligned_overlap_tokens": core_aligned_overlap,
        "aligned_rem_min": int(min(aligned_pool_sizes)),
        "mid_rem_min": int(min(mid_pool_sizes)),
        "mid_rem_lt32_rollouts": int(sum(1 for x in mid_pool_sizes if x < 32)),
        "mid_rem_median": float(np.median(mid_pool_sizes)),
    }


def summarize(masks, extra_list, lp, ref_masks=None):
    h_pos = hashlib.sha256()
    nlls, ex_nlls, offs, ex_offs, runs_l, rl_l = [], [], [], [], [], []
    aligned_full, aligned_ex = 0, 0
    overlaps = []
    for idx, (i, p0, L, a, b, full) in enumerate(masks):
        ps = np.array(full, dtype=int)
        ex = np.array(extra_list[idx], dtype=int)
        h_pos.update(ps.tobytes())
        lp_full = lp[a + p0 + ps].astype(np.float64)
        lp_ex = lp[a + p0 + ex].astype(np.float64)
        nlls.append(-lp_full)
        ex_nlls.append(-lp_ex)
        offs.append(ps)
        ex_offs.append(ex)
        aligned_full += int((lp_full >= LOG_ALIGNED).sum())
        aligned_ex += int((lp_ex >= LOG_ALIGNED).sum())
        breaks = np.where(np.diff(ps) > 1)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks + 1, len(ps)]
        lens = ends - starts
        runs_l.append(len(lens)); rl_l.append(float(lens.mean()))
        if ref_masks is not None:
            overlaps.append(len(set(full).intersection(ref_masks[idx][5])) / 64.0)
    an = np.concatenate(nlls)
    en = np.concatenate(ex_nlls)
    return {
        "pos_mask_sha256": h_pos.hexdigest()[:16],
        "total_labels": int(len(an)),
        "realized_aligned_full_pct": round(100.0 * aligned_full / len(an), 2),
        "realized_aligned_extra_pct": round(100.0 * aligned_ex / len(en), 2),
        "mean_nll_full": round(float(an.mean()), 4),
        "mean_nll_extra": round(float(en.mean()), 4),
        "p50_nll_extra": round(float(np.median(en)), 4),
        "mean_off256_full": round(float(np.concatenate(offs).mean()), 2),
        "mean_off256_extra": round(float(np.concatenate(ex_offs).mean()), 2),
        "mean_runs": round(float(np.mean(runs_l)), 2),
        "mean_run_len": round(float(np.mean(rl_l)), 2),
        "mean_overlap_with_aligned_pct": round(100.0 * float(np.mean(overlaps)), 2) if overlaps else 100.0,
    }


def main():
    rows = [json.loads(l) for l in (ROLL / "student.jsonl").open(encoding="utf-8")]
    off = np.load(ROLL / "student_lp.npz")["offsets"]
    lp = np.load(ROLL / "teacher_lp.npz")["tok_lp"].astype(np.float32)
    elig = get_eligible(rows, off, lp)
    print(f"Eligible rollouts: {len(elig)}")

    # Check exact match with C006 cov_50pct
    ref_masks, _, ref_extra, ref_meta = build_e22_masks(elig, lp, "aligned_teacher", seed=0)
    exact_match_c006 = 0
    for idx, (i, p0, L, a, b, full) in enumerate(ref_masks):
        c50 = c006_cov50_positions(lp[a + p0 : a + p0 + 256].astype(np.float64))
        if full == c50:
            exact_match_c006 += 1
    print(f"aligned_teacher exact match with C006 cov_50pct: {exact_match_c006}/{len(elig)} (core_aligned_overlap_tokens={ref_meta['core_aligned_overlap_tokens']})")
    print(f"aligned_rem_min={ref_meta['aligned_rem_min']} | mid_rem (0.1<=p<0.5): min={ref_meta['mid_rem_min']}, median={ref_meta['mid_rem_median']}, lt32={ref_meta['mid_rem_lt32_rollouts']}/{len(elig)}")

    out = {
        "n_eligible": len(elig),
        "aligned_teacher_exact_match_c006_cov50": exact_match_c006,
        "pool_meta": ref_meta,
        "policies": {},
    }
    for pol in ["aligned_teacher", "aligned_parent", "random_uniform", "random_posmatched", "middle_nll_band", "middle_nll_rank"]:
        ms, _, ex, meta = build_e22_masks(elig, lp, pol, seed=0)
        s = summarize(ms, ex, lp, ref_masks=ref_masks)
        s["shortages"] = meta["shortages"]
        out["policies"][pol] = s
        print(
            f"  {pol:18s} | sha={s['pos_mask_sha256']} | sh={s['shortages']:4d} | "
            f"al_full={s['realized_aligned_full_pct']:5.1f}% al_ex={s['realized_aligned_extra_pct']:5.1f}% | "
            f"nll_ex={s['mean_nll_extra']:.3f} | off={s['mean_off256_full']:6.2f} (ex={s['mean_off256_extra']:6.2f}) | "
            f"runs={s['mean_runs']:4.1f}x{s['mean_run_len']:3.2f} | ovlp={s['mean_overlap_with_aligned_pct']:5.1f}%"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
