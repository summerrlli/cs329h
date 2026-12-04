"""Build the minimal credential-free cloud input bundle after freezing the bank."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

CODE=['scripts/eval_readout.py','src/__init__.py','src/elicitation/__init__.py',
      'src/elicitation/readout_diagnostic.py','src/steering/__init__.py','src/steering/directions.py']

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-root',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    manifest={}
    for name in CODE:
        dest=a.out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.repo_root/name,dest)
        manifest[name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    for name in ('bank.json','directions.pt'):
        dest=a.out/'inputs'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.inputs/name,dest)
        manifest['inputs/'+name]=hashlib.sha256(dest.read_bytes()).hexdigest()
    (a.out/'input_manifest.json').write_text(json.dumps({'files':manifest},indent=2)+'\n')
    print(json.dumps({'files':len(manifest),'out':str(a.out)},indent=2))

if __name__=='__main__':main()
