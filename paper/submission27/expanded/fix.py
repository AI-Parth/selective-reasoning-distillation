from pathlib import Path
def edits(f,pairs):
 p=Path(f);s=p.read_text()
 for a,b in pairs:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s,encoding='ascii')
edits('main.tex',[(r'\section{Conclusion}',r'''\paragraph{Guide to the evidence.}
Appendices~\ref{app:horizon}--\ref{app:allocation} separate window length, position and allocation. Appendices~\ref{app:local}--\ref{app:scale} cover local agreement, replacement controls, alternative rankings and model differences. For gradient measurements and the continuation example see Appendices~\ref{app:geometry}--\ref{app:example}. Appendices~\ref{app:transfer}--\ref{app:stress} report external results, longer decoding, further training and sensitivity to seed and task selection.

\section{Conclusion}'''),(r'\section{Reproducing the Selection Rules}',r'\pdfbookmark[1]{Appendix A. Reproducing the selection rules}{aselection}\section{Reproducing the Selection Rules}'),(r'\section{Evaluation and Statistical Details}',r'\pdfbookmark[1]{Appendix B. Evaluation and statistical details}{beval}\section{Evaluation and Statistical Details}'),('For the span comparison, the gain falls','For the span comparison, the gain falls') if 'For the span comparison, the gain falls' in Path('main.tex').read_text() else ('For the span comparison, the gain would roughly halve','For the span comparison, the gain falls from 17.21 to 10.81 points'),('we select exactly 64 positions per window','we select 64 positions per window'),('A positive interaction can therefore persist','A positive interaction can therefore persist')])
edits('part1.tex',[(r'\clearpage\section{#1}',r'\clearpage\pdfbookmark[1]{#1}{sec#2}\section{#1}'),(r'\input{tables}',r'\input{tables}\captionsetup{hypcap=false}')])
edits('part2.tex',[('because the selected positions have similar teacher disagreement by construction','because all selected positions meet the same disagreement threshold')])
edits('part4.tex',[('A source can contribute many questions to a pooled evaluation while contributing very few to its retention estimate.', 'The two groups can have very different source compositions.'),('Both counts questions with at least one win and one loss.',r'The \emph{Both} column counts questions with at least one win and one loss.')])

