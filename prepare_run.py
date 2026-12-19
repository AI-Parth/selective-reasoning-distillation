from pathlib import Path
import json
d=Path('kaggle/14_horizons')
p=d/'matched.py'
e=Path('kaggle/06_eval_students/eval_students.py').read_text().split('def main():')[0]
e=e.replace('/kaggle/tmp/merged','/kaggle/temp/merged')+"""
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    if sys.argv[1]=='--merge':
        ONLY='^'+re.escape(sys.argv[2])+'$'
        sys.path.insert(0,os.path.dirname(next(iter(glob.glob('/kaggle/input/**/baselines.py',recursive=True)))))
        assert merge_all('/kaggle/working/adapters')==[sys.argv[2]]
    else: worker(*sys.argv[2:])
"""
compile(e,'eval','exec')
p.write_text(p.read_text().replace('__EVAL__',repr(e)),encoding='utf8')
m=json.loads(Path('kaggle/08_c0mix/kernel-metadata.json').read_text().replace('small-model-c0mix','small-model-matched-spans'))
m['code_file']='matched.py'
(d/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
