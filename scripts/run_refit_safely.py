#!/usr/bin/env python3
"""Stage archived original BART-SDFC first-lag code for NON-DESTRUCTIVE refitting.

Dry-run by default. --execute may take substantial CPU, RAM and >400 MB disk;
not all systems have the pinned scientific environment. No auto-downloads.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT/'reproducibility_code/bart_sdfc_rerun.py'
DATA=ROOT/'reproducibility_code/foods_bart_outputs/model_data_1990_2025.csv'
FCAST=ROOT/'oos_monthly_forecasts_for_dm.csv'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true',help='Actually start resource-intensive BART MCMC')
    ap.add_argument('--output-dir',type=Path,help='Unique new run directory; must not exist')
    args=ap.parse_args()
    runid=dt.datetime.now(dt.timezone.utc).strftime('rerun_%Y%m%dT%H%M%SZ')
    target=args.output_dir or ROOT/'runs'/runid
    target=target.resolve()
    if target.exists():raise FileExistsError('Refuse overwrite: '+str(target))
    settings={'SDFC_TREES':'30','SDFC_CHAINS':'4','SDFC_TUNE':'8000','SDFC_DRAWS':'8000',
        'SDFC_SENS_DRAWS_PER_CHAIN':'500','SDFC_HORIZON':'12','SDFC_SEED':'20261103'}
    print('Run directory:',target)
    print('Original script SHA256:',sha(ORIG))
    if not DATA.exists():
        print('DATA_NOT_INCLUDED: code-only package omits empirical datasets. Obtain the data lawfully and use the full archived bundle before attempting this refit.')
        return
    print('Original input SHA256:',sha(DATA))
    print('Pinned original settings:',json.dumps(settings))
    print('Command:',sys.executable,'reproducibility_code/bart_sdfc_rerun.py')
    if not args.execute:
        print('DRY_RUN: No files created and no BART refit started. Use --execute to start.')
        return
    (target/'reproducibility_code/foods_bart_outputs').mkdir(parents=True)
    shutil.copy2(ORIG,target/'reproducibility_code/bart_sdfc_rerun.py')
    shutil.copy2(DATA,target/'reproducibility_code/foods_bart_outputs/model_data_1990_2025.csv')
    shutil.copy2(FCAST,target/'oos_monthly_forecasts_for_dm.csv')
    (target/'input_provenance.json').write_text(json.dumps({
        'source_script':str(ORIG),'source_script_sha256':sha(ORIG),
        'source_data_sha256':sha(DATA),'source_benchmarks_sha256':sha(FCAST),
        'settings':settings, 'python':sys.version},indent=2))
    env=os.environ.copy();env.update(settings)
    env.setdefault('PYTENSOR_FLAGS','cxx=,mode=FAST_COMPILE,linker=py')
    log=target/'run_stdout_stderr.log'
    with log.open('w',encoding='utf8') as stream:
        result=subprocess.run([sys.executable,str(target/'reproducibility_code/bart_sdfc_rerun.py')],
             cwd=target,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
    (target/'run_status.json').write_text(json.dumps({'exit_code':result.returncode,
        'stdout_stderr':str(log),'full_fit_complete':result.returncode==0},indent=2))
    if result.returncode:
        raise SystemExit(f'BART refit failed (exit={result.returncode}); inspect {log}')
    print('Refit process completed. Further numerical validation is necessary:',target)

if __name__=='__main__':main()
