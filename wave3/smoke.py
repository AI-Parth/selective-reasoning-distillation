"""CPU integration smoke test using archived GSM prefixes and simulated predictions only."""
from pathlib import Path
import tempfile,json,runpy,sys,types
import score
root=Path(__file__).resolve().parent
def mod(k):return runpy.run_path(str(next((root/'seed0').glob(k+'*/run.py'))))
p=mod('56')
old=json.loads((root.parent/'results/icml_v2/E19_execution_replication/e19_s0/e19_gsm_cohort.json').read_text(encoding='utf8'))
# Exercise sampling, four prefix variants, and grading without network, GPUs or model weights.
class Tokenizer:
    def apply_chat_template(self,chat,**kwargs): return chat[0]['content']
    def encode(self,text,**kwargs):return [ord(c) for c in text]
class B:
    INSTR=' finish'
    grade=staticmethod(lambda g,t:t.endswith(str(g)))
class Engine:
    def generate(self,items,params):
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text='10',token_ids=[1],finish_reason='stop')]) for _ in items]
sys.modules['datasets']=types.SimpleNamespace(load_dataset=lambda *a,**kw:[dict(question='Q',answer='First <<2+3=5>>5\nThen <<5*2=10>>10\n#### 10')]*1163)
sys.modules['vllm']=types.SimpleNamespace(SamplingParams=lambda **kw:kw)
sys.modules['vllm.inputs']=types.SimpleNamespace(TokensPrompt=lambda **kw:kw)
with tempfile.TemporaryDirectory() as t:
    t=Path(t)
    for job in ['56','57','59','60','61','62']:
        a=mod(job)
        a['measure']('test',Engine(),Tokenizer(),B,t)
        rows=score.records(t/'test.prefix.jsonl')
        assert len(rows)==3116
        data,ref=score.extract(rows)
        assert sum(data['gsm/D/correct'].values())==587
        print(job,len(ref),'simulated predictions checked')
    assert score.compare({1:1,2:0},{1:0,2:0})['delta_pp']==50
    d=t/'students';d.mkdir()
    runs=[]
    for arm in ('retain','swap'):
        name='wave59_'+arm+'_s0';runs.append(dict(name=name))
        (d/(name+'.prefix.jsonl')).write_bytes((t/'test.prefix.jsonl').read_bytes())
        with (d/(name+'.jsonl')).open('w') as f:
            for ds,n in [('gsm8k',1319),('math500_l1-3',238)]:
                for i in range(n):print(json.dumps(dict(ds=ds,id=i,question='test',answer=10,correct=True)),file=f)
        pad=t/'adapters'/name;pad.mkdir(parents=True)
        (pad/'train_log.json').write_text(json.dumps(dict(steps=155,n_supervised_tokens=68672)))
    (t/'wave3_summary.json').write_text(json.dumps(dict(experiment_id='w3-59-band-large-s0',runs=runs)))
    assert next(iter(score.analyze(t)['paired'].values()))['gsm8k']['delta_pp']==0
    print('Paired report PASS')

