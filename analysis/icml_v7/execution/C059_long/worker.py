import gc,hashlib,json,math,os,random,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXPERIMENT_ID = "c055-86-thinking-mode-3s"
MODEL_NAME = "Qwen/Qwen3-0.6B"
TEACHER_MODEL = "Qwen/Qwen3-8B"
LOG_STRONG = math.log(0.1)
LOG_ALIGNED = math.log(0.5)
DATA_DIR = Path("/kaggle/working/c059_data")
CACHE_DIR = Path("/kaggle/temp/c055_think_cache")
EVAL_MAX_TOKENS = 4096
SEEDS = [0, 1, 2]
ARMS = ["Strong8", "Random8"]
JOBS = [(s, a) for s in SEEDS for a in ARMS]


def paths():
    root = Path("/kaggle/input")
    return next(root.rglob("students_lib.py")).parent


def extract_after_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return ""


def grade_thinking(B, gold: str, text: str):
    if "</think>" in text:
        post = text.split("</think>")[-1].strip()
        return bool(B.grade(gold, post))
    # If truncated inside <think>, only accept an explicit \boxed{...} final answer, never a stray number
    if "\\boxed{" in text:
        return bool(B.grade(gold, text))
    return False


def fmt_think(tok, q: str, instr: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": q + instr}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )



def execute(*args,gpu='0'):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='0')
    subprocess.run([sys.executable,__file__,*map(str,args)],env=env,check=True)
def mount(name):
    found=[p for p in Path('/kaggle/input').rglob(name) if p.is_dir()]
    assert len(found)==1,found
    return found[0]

def record(c,p,tok,B):
    ids=list(c.token_ids)
    assert 0<len(ids)<=4096
    result={**p,"gen_ids":ids,"output":c.text,"finish":c.finish_reason}
    for cap in (2048,4096):
        txt=c.text if len(ids)<=cap else tok.decode(ids[:cap],skip_special_tokens=True)
        closed="</think>" in txt
        result[str(cap)]={"correct":bool(grade_thinking(B,p['answer'],txt)),
            "strict":bool(closed and B.grade(p['answer'],txt.split('</think>')[-1].strip())),
            "closed":closed,"tokens":min(len(ids),cap),
            "truncated":len(ids)>cap or (len(ids)==cap and c.finish_reason=="length")}
    return result
def evaluate(arm):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from vllm import LLM, SamplingParams
    sys.path.insert(0,str(paths()))
    import baselines as B,students_lib as SL
    target=MODEL_NAME
    dest=Path('/kaggle/working/c059_eval')
    dest.mkdir(exist_ok=True)
    if arm!='base':
        pt=mount('c059_adapters')/('c059_'+arm+'_s0')/'adapter.pt'
        ad=torch.load(pt,map_location="cpu",weights_only=True)
        (dest/(arm+'_source.sha256')).write_text(hashlib.sha256(pt.read_bytes()).hexdigest())
        m=AutoModelForCausalLM.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"],dtype=torch.float32)
        SL.build(m,ad['arch'],ad['rank'],ad['alpha'])
        assert not m.load_state_dict(ad['state'],strict=False).unexpected_keys
        plain=AutoModelForCausalLM.from_config(m.config,dtype=torch.float32)
        plain.load_state_dict(SL.merge_to_plain(m),strict=False);plain.tie_weights()
        target='/kaggle/temp/c059_'+arm
        plain.half().save_pretrained(target);AutoTokenizer.from_pretrained(MODEL_NAME,revision=os.environ["STUDENT_SHA"]).save_pretrained(target)
        del m,plain,ad;gc.collect()
    llm=LLM(model=target,revision=os.environ['STUDENT_SHA'] if arm=='base' else None,dtype='half',max_model_len=8192,gpu_memory_utilization=.88,seed=0)
    tok=llm.get_tokenizer()
    probs=B.load_problems(None)
    assert len({x['id'] for x in probs})==len(probs)==1557
    with (dest/(arm+'.jsonl')).open('w') as f:
        for start in range(0,len(probs),128):
            batch=probs[start:start+128]
            prompts=[fmt_think(tok,p['question'],B.INSTR) for p in batch]
            assert all(len(tok.encode(q))+4096<=8192 for q in prompts)
            outs=llm.generate(prompts,SamplingParams(temperature=0.,max_tokens=4096))
            assert len(outs)==len(batch)
            for p,o in zip(batch,outs):
                f.write(json.dumps(record(o.outputs[0],p,tok,B))+'\n')
            f.flush()
if __name__=='__main__':
    if '--eval' in sys.argv:evaluate(sys.argv[2])
    else:
        with ThreadPoolExecutor(2) as pool:
            tasks=[pool.submit(execute,'--eval',arm,gpu=str(j)) for j,arm in enumerate(ARMS)]
            for task in tasks:task.result()
        execute('--eval','base')
