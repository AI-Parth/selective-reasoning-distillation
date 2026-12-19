from pathlib import Path
import numpy as np,json
R=Path('../../../results');V=R/'icml_v2';W=R/'icml_v3'
import re
for k in Path('data/tables.tex').read_text().split('newcommand')[1:]:
 if k.split('}')[0][2:] in ["CapChange","Clustered","LeaveTask","Reweight"]:print(k.split('}')[0],k.split('midrule')[1].split('bottomrule')[0].replace(' & ',' ').replace(chr(92),'').replace('$',''))
