from pathlib import Path
import zipfile,json,subprocess,sys,hashlib
p=Path('paper/study.tex')
p.write_text(p.read_text().replace('at fixed density count','at a fixed number of targets').replace(r'2\times10^{-4}','0.0002').replace('the ranking of interventions on a fixed problem and the ranking of trained models agree with local predictions','local measurements predict which branch will succeed and which training recipe improves accuracy').replace('9,442 positions','9,442 positions').replace('fit rank-8','fit rank-8'))
p=Path('render_study.py')
p.write_text(p.read_text(encoding='utf-8-sig').replace("    start=sec","    start=sec\n    if pg==6:page=page.replace(r'\\bibliographystyle{plainnat}',r'\\section*{References}')").replace('BodyI','BodyI'),encoding='utf8')
subprocess.run([sys.executable,'render_study.py'],check=True)
d=Path('kaggle/14_horizons')
src=(d/'matched.py').read_text(encoding='utf8')
nb={'nbformat':4,'nbformat_minor':4,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[{'cell_type':'markdown','metadata':{},'source':['# Matched supervision spans\nPrivate pilot. Attach small-model-students and small-model-rollouts. Requires Internet and two T4s. The last cell launches four training and evaluation jobs in two sequential pairs.']}]}
for cmd in ['%%writefile /kaggle/working/matched.py\n'+src,'!nvidia-smi -L','import subprocess,sys\nsubprocess.run([sys.executable,"/kaggle/working/matched.py"],check=True)']:
    nb['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=cmd.splitlines(True)))
(d/'MatchedSpans.ipynb').write_text(json.dumps(nb,indent=1))
baseline=json.loads(Path('results/d1mix/d1mix/results.json').read_text())
for k in ('configs','items'):
    baseline[k]={n:v for n,v in baseline[k].items() if n in ('greedy','SC_n2','SC_n4','SC_n8','SC_n16')}
Path('results/mixed_summary.json').write_text(json.dumps(baseline))
p=Path('analysis/rft_comparison.py')
p.write_text(p.read_text().replace('d1mix/d1mix/results.json','mixed_summary.json'))
Path('paper/REPLAY.md').write_text("""# Fork study | private replication materials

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
""")
files=['paper/'+f for f in ['study.tex','study.bib','ForkStudy.pdf','figs/selection.pdf','figs/selection.png']]+['analysis/'+f+'.py' for f in ['routing','paired','selection_figure','controlled_horizon','rft_comparison']]+['results/'+f for f in ['routing_features.npz','accuracy.npz','routing.json','paired.json','rft_summary.json','mixed_summary.json','rft_comparison.json','mask_audit.json','horizon/long.json','horizon/horizon.json','students/fork_eval.json']]+[p.as_posix() for p in d.iterdir() if p.is_file()]
with zipfile.ZipFile('ForkReplication.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f)
    z.write('paper/REPLAY.md','README.md')
with zipfile.ZipFile('ForkReplication.zip') as z:
    assert z.testzip() is None
    z.extractall('verify_study')
for script in ['routing.py','paired.py','rft_comparison.py']:
    subprocess.run([sys.executable,'analysis/'+script,'--replay'],cwd='verify_study',stdout=subprocess.DEVNULL,check=True)
for f in ['routing','paired','rft_comparison']:
    path=Path('results/'+f+'.json')
    assert json.loads(path.read_text())==json.loads((Path('verify_study')/path).read_text())
print('All replays match')
