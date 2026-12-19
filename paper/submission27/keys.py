import numpy as np
o=np.load('paper/submission27/reanalysis/outcomes.npz')
print([k for k in o if k.endswith('__gsm8k') and not ('_s1' in k or '_s2' in k)])
print(set(k.split('__')[-1] for k in o))
