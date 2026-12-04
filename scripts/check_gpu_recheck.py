#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path
from gpu_recheck_common import load

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
a = p.parse_args()
run = Path(a.run).resolve()
submission = load(run / 'submission.json')
ids = ','.join(submission.get('jobs', {}).values())
print('RUN_DIRECTORY=' + str(run))
if ids:
    for command in [['squeue', '-j', ids], ['sacct', '-j', ids, '--format=JobID,JobName%24,State,ExitCode,Elapsed']]:
        subprocess.run(command, check=False)
for name in (['build_status.json'] if submission.get('check_only') else ['build_status.json', 'analysis/STATUS.json']):
    if (run / name).exists():
        j = load(run / name)
        print(name, json.dumps({k: v for k, v in j.items() if k in ['status', 'complete', 'error', 'unit_status_counts', 'benchmark_samples', 'accuracy_settings']}))
    else:
        print(name + ': not written yet (pending/running/failed before report; not proof of completion)')
if submission.get('check_only'):
    print('CHECK-ONLY succeeded when build_status.json complete=true AND the build Slurm job completed with exit 0:0. No benchmark CSV is expected.')
else:
    print('Finished successfully only when analysis/STATUS.json has complete=true AND Slurm jobs completed with exit 0:0.')
