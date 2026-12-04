#!/usr/bin/env python3
"""Plan or submit build -> independent allocations -> collection. No login-node GPU work."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from gpu_recheck_common import load, save, sha, source_files, job_id, plan, verify_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--account', default='TRA25006')
    p.add_argument('--config', default='experiments/configs/gpu_recheck_focus.json')
    p.add_argument('--submit', action='store_true')
    p.add_argument('--check-only', action='store_true', help='Submit build, CPU/GPU validation and recording smoke tests only; no performance sweep')
    a = p.parse_args()
    source = Path(__file__).resolve().parents[1]
    config_path = (source / a.config).resolve()
    c = load(config_path)
    selected_plan = plan(c)
    if a.check_only:
        selected_plan = dict(status='BUILD/INTEGRATION CHECK ONLY; no benchmark samples requested',
                             allocations=1, timing_samples=0, initial_accuracy_settings=0)
    print(json.dumps(selected_plan, indent=2))
    if not a.submit:
        print('PLAN ONLY. Add --submit to create a run and submit jobs.')
        return
    # Git checkouts are editable. Each submitted run gets its own frozen manifest.
    if (source / 'GPU_SOURCE_MANIFEST.json').exists():
        verify_manifest(source)
    if not shutil.which('sbatch'):
        raise RuntimeError('sbatch unavailable: submit from a Lonestar6 login node')
    out = Path(a.out).expanduser().resolve()
    if out == source or source in out.parents:
        raise ValueError('--out must be outside the repository to keep the source snapshot finite')
    # Never overwrite an earlier submission, partial or completed.
    out.mkdir(parents=True, exist_ok=False)
    for name in ['source', 'slurm', 'submission_logs', 'sessions', 'analysis']:
        (out / name).mkdir()
    for rel in source_files(source):
        target = out / 'source' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / rel, target)
    save(out / 'source/GPU_SOURCE_MANIFEST.json', dict(files={r.as_posix(): sha(out / 'source' / r) for r in source_files(out / 'source')}))
    save(out / 'config.json', c)
    save(out / 'plan.json', selected_plan)
    submission = dict(run_directory=str(out), jobs={}, state='submitting', submit_attempts=[], check_only=a.check_only)
    save(out / 'submission.json', submission)
    slurm = out / 'source/scripts/tacc_gpu_recheck.sbatch'

    def submit(stage, dependency=None, array=None, time='04:00:00'):
        command = ['sbatch', '--parsable', '--account', a.account,
                   '--job-name', 'nbody-' + stage, '--time', time,
                   '--output', str(out / 'slurm/%x-%A_%a.out'),
                   '--error', str(out / 'slurm/%x-%A_%a.err')]
        if dependency:
            command += ['--dependency', 'afterany:' + dependency]
        if array:
            command += ['--array', array]
        command += [str(slurm), str(out), stage]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        (out / 'submission_logs' / (stage + '.stdout.txt')).write_text(result.stdout, encoding='utf-8')
        (out / 'submission_logs' / (stage + '.stderr.txt')).write_text(result.stderr, encoding='utf-8')
        submission['submit_attempts'].append(dict(stage=stage, command=command, returncode=result.returncode))
        save(out / 'submission.json', submission)
        if result.returncode:
            raise RuntimeError('sbatch failed; inspect submission_logs/' + stage + '.stderr.txt')
        jid = job_id(result.stdout)
        submission['jobs'][stage] = jid
        save(out / 'submission.json', submission)
        print(stage, jid, flush=True)
        return jid

    try:
        build = submit('build', time='01:00:00')
        if not a.check_only:
            sessions = submit('session', dependency=build, array='0-{}%1'.format(c['sessions'] - 1))
            submit('collect', dependency=sessions, time='00:15:00')
        submission['state'] = 'submitted'
    except Exception:
        submission['state'] = 'partial submission: inspect jobs and logs before resubmitting'
        raise
    finally:
        save(out / 'submission.json', submission)
    print('RUN_DIRECTORY=' + str(out))
    print('Jobs use afterany with explicit build/validation gates; failures become reports, not silent successes.')


if __name__ == '__main__':
    main()
