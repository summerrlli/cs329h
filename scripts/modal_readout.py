"""Run a frozen Gemma9B readout diagnostic; private inputs are staged before launch."""
import json
import os
from pathlib import Path
import subprocess
import time
import modal

PREFIX="cs329h-format-20261128"
volume=modal.Volume.from_name("cs230-runs",create_if_missing=False)
image=(modal.Image.debian_slim(python_version="3.11")
       .uv_pip_install("torch==2.14.0","transformers==5.17.0","accelerate==1.15.0",
                       "numpy==2.4.6","sentencepiece==0.2.1")
       .env({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1",
             "TOKENIZERS_PARALLELISM":"false"}))
app=modal.App("cs329h-format-readout-diagnostic",image=image)

@app.function(gpu="H100",cpu=4,memory=49152,timeout=14400,
              max_containers=1,scaledown_window=2,retries=0,volumes={"/vol":volume})
def evaluate(smoke:bool=False):
    import hashlib
    root=Path('/vol')/PREFIX
    manifest=json.loads((root/'input_manifest.json').read_text())
    for name,expected in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'frozen upload mismatch: {name}')
    bank=json.loads((root/'inputs/bank.json').read_text())
    if not smoke:
        passed=root/'results/smoke/summary.json'
        if not passed.exists():
            raise RuntimeError('tiny seven-arm cloud smoke must complete before full execution')
        previous=json.loads(passed.read_text())
        smoke_meta=json.loads((passed.parent/'metadata.json').read_text())
        for code in ['scripts/eval_readout.py','src/elicitation/readout_diagnostic.py','src/steering/directions.py']:
            if smoke_meta['code'][Path(code).name] != manifest['files'][code]:
                raise RuntimeError('code changed after smoke; repeat cloud smoke before full run')
        from_hash=hashlib.sha256(json.dumps(bank,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        if previous['bank_hash']!=from_hash or previous['n_scores']!=84 or previous['n_generations']!=12:
            raise RuntimeError('smoke does not match this frozen bank/workload')
    out=root/'results'/('smoke' if smoke else 'full')
    out.mkdir(parents=True,exist_ok=True)
    command=['python','scripts/eval_readout.py','--inputs',str(root/'inputs'),
             '--model-path',str(root/'model'),'--out',str(out)]
    if smoke:command.append('--smoke')
    t=time.monotonic();timed_out=False
    with (out/'execution.log').open('a') as log:
        process=subprocess.Popen(command,cwd=root,env={**os.environ,'PYTHONPATH':str(root)},
                                 stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic()-t>=14000:
                timed_out=True;process.terminate()
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
                break
            volume.commit();time.sleep(15)
        log.write(f'\nreturncode={process.returncode}; timed_out={timed_out}\n')
    volume.commit()
    result={'returncode':124 if timed_out else process.returncode,'elapsed_seconds':time.monotonic()-t,
            'path':str(out),'smoke':smoke}
    if (out/'summary.json').exists():
        summary=json.loads((out/'summary.json').read_text())
        result['counts']={k:summary[k] for k in ('n_scores','n_generations','bank_hash')}
    return result

@app.local_entrypoint()
def main(smoke:bool=False):
    print(json.dumps(evaluate.remote(smoke),indent=2))
