from pathlib import Path
s=Path('paper/refs.bib').read_text(encoding='utf8')
refs=[r for r in s.split('@') if any(k in r[:60] for k in ['hu2022lora','wang2023sc','agarwal2024gkd','lin2024criticaltokens'])]
Path('paper/study.bib').write_text(''.join('@'+x for x in refs)+"""@article{liang2026adwin,
author={Liang, Kun and Tang, Chenming and Bai, Clive and Liu, Weijie and Yang, Saiyong and Wu, Yunfang},
title={{ADWIN}: Adaptive Windows for Horizon-Aware On-Policy Distillation},
journal={arXiv preprint arXiv:2605.28396},year={2026}}
""",encoding='utf8')
