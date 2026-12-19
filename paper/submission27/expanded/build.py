from pathlib import Path
p=Path
s=p('original.tex').read_text()
s=s.replace(r'\section{Discussion}',p('mechanism.tex').read_text()+'\n'+r'\section{Discussion}').replace(r'\end{document}', '\n'.join(r'\input{'+a.stem+'}' for a in sorted(p('.').glob('part*.tex')))+'\n'+r'\end{document}')
s=s.replace(r'\usepackage{tikz}',r'\usepackage{tikz}\usetikzlibrary{plotmarks}')
s=s.replace('Except for the allocation comparisons','In the main experiments, except for the allocation comparisons')
s=s.replace('All changes are in percentage points','Unless stated otherwise, changes are in percentage points')
s=s.replace('We use this smaller budget','We use this smaller budget')
s=s.replace(r'\section{Reproducing the Selection Rules}',r'\section{Reproducing the Selection Rules}')
s=s.replace('The intervention hardens all 64 targets.',r'The intervention hardens all 64 targets. Appendix~\ref{app:targets} tests the source of aligned targets separately.')
s=s.replace('frozen trajectories','frozen trajectories')
s=s.replace('The endpoint can be hard',r'Appendix~\ref{app:coverage} reports adjacent contrasts. The endpoint can be hard')
s=s.replace('We distinguish the planned',r'Appendices~\ref{app:horizon}--\ref{app:stress} also report exploratory studies with different budgets and seed counts. We distinguish the planned')
s=s.replace('These results delimit what one can infer from either local imitation or a single aggregate accuracy.',r'These results delimit what one can infer from either local imitation or a single aggregate accuracy.')
s=s.replace('synthesized literature','synthesized literature').replace('consulted literature','synthesized related work')
p('main.tex').write_text(s,encoding='ascii')
p('tables.tex').write_text(p('data/tables.tex').read_text().replace('-0.00 ','0.00 '),encoding='ascii')

