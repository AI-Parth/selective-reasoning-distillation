# Fork study | private replication materials

Run these commands from the extracted directory using Python 3.12.

    python -m pip install numpy scipy scikit-learn tokenizers matplotlib
    python analysis/routing.py --replay
    python analysis/paired.py
    python analysis/rft_comparison.py
    python analysis/selection_figure.py

The analysis used NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and tokenizers 0.23.3. Times, random streams and last digits can vary across versions. Compile paper/study.tex with pdflatex, bibtex study, then two pdflatex passes from paper/. The supplied PDF uses a separate typesetting pass.

## Included evidence
- routing_features.npz contains consecutive four-candidate blocks sorted by position. X,Y are training features and outcomes. x,y and entropy are held out. Features have shape (candidates, five offsets, three numeric comparison features). Replay refits each model. Bootstrap seed 720, permutation seed 123.
- accuracy.npz stores aligned binary predictions, model names and datasets. paired.py uses seed 41 and 5,000 paired resamples. This file omits prompts and IDs. Row sorting differs from the original controlled_horizon.py bootstrap, so its interval endpoints can differ slightly.
- mixed_summary.json and rft_summary.json retain per-item outcomes in benchmark order. The paired comparison assumes identical item order across exports. It checks both task sizes and reported means. No ID-level join was available.
- fork_eval.json, horizon.json and long.json are historical diagnostics. Full regeneration of probes, training and raw rollouts needs the original project inputs. The long lexical score has access to full original suffixes. It is unsuitable as an online estimate.

## Pending experiment
The private Kaggle launcher is in kaggle/14_horizons. Use the script with its metadata or the notebook, not both. No GPU results are included for this pilot. Use two T4s and the existing private data sources in kernel-metadata.json. The launcher trains error and random arms concurrently with separate GPUs at each span. It uses functions from the private students dataset. Verify availability of inputs, software compatibility and remaining quota before execution. The job has no measured runtime yet. Run each seed as a separate saved version with MATCH_SEED set to 0, 1 or 2. MATCH_SPANS defaults to 32,256. The audit also covers 64 and 128 and a prefix mask. It only validates masks, not model training. The prefix mask is a static control and does not implement ADWIN.

Preserve the split, compare paired accuracy on both tasks, report each seed with uncertainty, and log actual wall time, generated tokens, scoring and training costs. Do not pool training seeds as independent questions. Before making a capacity claim, repeat with Qwen3-1.7B and a second family using its own tokenizer-compatible teacher and regenerated rollouts. A matched run alone cannot demonstrate a causal connection between preview and learning spans.

The archive contains private dataset identifiers in Kaggle metadata. Remove those identifiers and obtain redistribution permissions before any anonymous public release.
