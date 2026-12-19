from pathlib import Path
import re,shutil
O=Path(__file__).parent
d=O/'paper';p=Path('analysis/review_response/revision')
for f in p.iterdir():
    if f.suffix in ('.bst','.sty','.bib') or f.stem in ('tables','part1','part2','part3','part4','part5') and f.suffix=='.tex':shutil.copy2(f,d/f.name)
lines=(p/'main.tex').read_text(encoding='utf8').splitlines()
def block(i,j):
    return '\n'.join(lines[i-1:j])+'\n'
head=block(1,32)
head=re.sub(r'\\icmltitle\{.*\}',lambda _:r'\icmltitle{Allocating Token Supervision in Reasoning Distillation\texorpdfstring{\\}{ }Repair and Retention Beyond Aggregate Accuracy}',head)
head=head.replace('Repair and Retention in Selective Reasoning Distillation','Allocating Token Supervision in Reasoning Distillation')
design=block(69,103).replace('we generate a greedy and a sampled response','the original archives contain one greedy and one sampled response').replace('for two epochs, using shuffle seeds 0, 1 and 2','for two epochs with the run seeds specified in each study')
text=(O/'body.tex').read_text(encoding='utf-8-sig').replace('@@RELATED@@',block(59,68)).replace('@@DESIGN@@',design)
text=text.replace('The preceding comparison changes most of the positions in each window.', 'The rank and contiguous rules can select very different positions.')
text=text.replace('16 independent decoding attempts','16 sampled decoding attempts').replace('Our archive fixes','Our main comparison fixes')
text=text.replace(r'\section{How Much Does the Reference Matter?}',r'\subsection{Alternative rankings on the original archive}'+'\n'+block(233,264)+'\n'+r'\section{How Much Does the Reference Matter?}')
tail=block(400,412)
tail+=block(413,439).replace('The instruction appended','For the original mixed archives, the instruction appended').replace('The allocation study (Global, Span and Fixed 64)','The earlier three-arm allocation study (Global, Span and Fixed 64)').replace('The matched Qwen experiment','The original matched Qwen experiment')
tail+=r'''
\paragraph{Common-recipe allocation experiment.}
All policies in Table~\ref{tab:allocation} use cosine decay without warmup. Stored half-precision scores are promoted to single precision before thresholding. Global ties are resolved by archive order and then position. Within windows we use a stable ordering. At the cutoff, A selects 13 of 41 tied positions and B selects 14 of 24. The core arms train on 334 microbatches per fit. In the seed-zero logs the ratios of largest to smallest effective token weight are 6.99, 17.75, 17.00 and 17.00 respectively. These ratios describe only the extremes.
\paragraph{Additional archives.}
We generate 11,208 responses per archive at a cap of 768. Generation seed pairs are (101,1010), (202,2020) and (303,3030). Binned sampling seeds are 1001, 2002 and 3003. We retain failed traces of at least 260 tokens before checking window eligibility. Supervised positions per epoch are 130,112, 126,528 and 127,680, with 167, 162 and 165 updates per fit. Generation checks found no exact sequence duplicates within each filtered archive or against the original failures. Identical prompts recur across archives.
'''
tail+=(O/'extra.tex').read_text(encoding='utf-8-sig')
tail+=block(440,489).replace(r'\subsection{Resampling}',r'\clearpage\subsection{Resampling}').replace('Evaluation and Statistical Details','Earlier Evaluation and Statistical Details').replace('Table~\\ref{tab:domains} breaks down Table~\\ref{tab:transfer} by benchmark.',r'Table~\ref{tab:domains} breaks down the earlier comparisons by benchmark. Eight compares strong with aligned selection. Bands compares a policy taking up to 64 strong sites and filling the rest with evenly spaced aligned sites (\mix{}) with 32 reserved aligned positions (Reserve32). Spans compares variable contiguous spans with full global pooling under the original schedule.').replace('All other intervals are descriptive and unadjusted across the study.', 'Other intervals in these earlier analyses are descriptive.')
tail+=r'''
\subsection{Earlier external comparisons}
These studies preceded the additional rollout archives. The Eight comparator here is the aligned control. The newer suite in Section~\ref{sec:transfer} prioritizes the position-matched random control.
'''
tail+=block(291,318).replace('[t]','[h]').replace('Appendix~\\ref{app:external} details the filters and limitations of text-only evaluation.','')
tail+=r'''
\paragraph{Reading the historical analyses.}
The following appendices report the original experiments that motivated the subsequent controlled comparisons. Unless specified otherwise, Global, Fixed and Span in these analyses refer to the earlier training schedule. Earlier three-seed results and the five-seed results of Section~\ref{sec:global} come from separate fits.
'''
tail+=block(491,495)
tail=tail.replace('For $I$,',r'For the historical interaction $I=D_{\mathrm{Eight}}-D_{\mathrm{Spans}}$,')
tail+=(O/'newchecks.tex').read_text(encoding='utf-8-sig')
(d/'main.tex').write_text(head+text+'\n'+tail,encoding='utf8')
f=d/'part5.tex';s=f.read_text(encoding='utf8')
s=s[:s.index('Pooling the 128,832')]+r'''The window pool assigns 17 to 132 labels per eligible trace, with median 63. Introducing a per-window quota replaces 15,835 of the 128,832 selected positions under the training precision convention. On the 1,950 original matched windows, the 56-slot rule and the strong replacement rule share all 124,800 positions because each window contains at least eight strong sites.'''
s=s.replace('Neither those intervals nor the checks here quantify the effect of collecting a different training archive.', 'The separate sampled-archive analysis in the main paper examines new trajectories on the same prompts.')
f.write_text(s,encoding='utf8')
with (d/'references.bib').open('a',encoding='utf8') as f:f.write(r'''
@article{minerva,author={Aitor Lewkowycz and Anders Andreassen and David Dohan and others},title={Solving Quantitative Reasoning Problems with Language Models},journal={arXiv preprint arXiv:2206.14858},year={2022}}
@article{mmlupro,author={Yubo Wang and Xueguang Ma and Ge Zhang and others},title={{MMLU-Pro}: A More Robust and Challenging Multi-Task Language Understanding Benchmark},journal={arXiv preprint arXiv:2406.01574},year={2024}}
''')
