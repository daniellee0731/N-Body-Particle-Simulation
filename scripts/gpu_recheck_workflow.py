#!/usr/bin/env python3
"""Build/validate and run the frozen confirmation plan on an allocated GPU."""
import argparse
import datetime
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from gpu_recheck_common import load, save, sha, validate_config, verify_manifest, validate_bench, validate_accuracy


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def environment():
    command = ['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv']
    r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError('nvidia-smi unavailable in GPU allocation: ' + r.stdout)
    return dict(utc=now(), host=platform.node(), platform=platform.platform(), nvidia_smi=r.stdout,
                slurm={k: v for k, v in os.environ.items() if k.startswith('SLURM_')},
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def execute(command, log, cwd, timeout, commands):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(argv=list(map(str, command)), started_utc=now(), log=str(log))
    commands.append(receipt)
    with log.open('w', encoding='utf-8') as f:
        try:
            r = subprocess.run(list(map(str, command)), cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT,
                               timeout=timeout, check=False)
            receipt['returncode'] = r.returncode
        except subprocess.TimeoutExpired:
            receipt.update(returncode=None, timed_out=True, ended_utc=now())
            raise
    receipt['ended_utc'] = now()
    if r.returncode:
        raise RuntimeError('Command failed ({}): inspect {}'.format(r.returncode, log))
    return log.read_text(encoding='utf-8', errors='replace')


def build(run):
    source = run / 'source'
    c = validate_config(load(run / 'config.json'))
    status = dict(status='running', complete=False, started_utc=now(), commands=[])
    try:
        verify_manifest(source)
        status['environment'] = environment()
        execute(['cmake', '-S', source, '-B', run / 'build', '-DCMAKE_BUILD_TYPE=Release',
                 '-DNBODY_ENABLE_CUDA=ON', '-DNBODY_ENABLE_OPENGL=OFF',
                 '-DNBODY_BUILD_TESTS=ON', '-DCMAKE_CUDA_ARCHITECTURES=80'], run / 'configure.log', source, 600, status['commands'])
        execute(['cmake', '--build', run / 'build', '--parallel', '4'], run / 'build.log', source, 1800, status['commands'])
        binary = run / 'build/nbody_gpu_recheck'
        if not binary.is_file():
            raise RuntimeError('CUDA executable missing; CPU-only fallback is not accepted')
        # Includes the independent FP64 GPU adapter tests, not just a CPU skip.
        execute(['ctest', '--test-dir', run / 'build', '--output-on-failure', '--timeout', '600'],
                run / 'validation.log', source, 1200, status['commands'])
        execute(['python3', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_gpu_recheck_workflow.py', '-v'],
                run / 'workflow_tests.log', source, 120, status['commands'])
        smoke = run / 'smoke'
        smoke.mkdir(exist_ok=True)
        for backend in ['cuda-naive', 'cuda-tiled', 'cuda-packed-naive', 'cuda-packed-tiled', 'cuda-fused', 'cuda-bh']:
            recording = smoke / (backend + '.nbody')
            execute([run / 'build/nbody_simulate', '--config', 'experiments/configs/gpu_smoke.json',
                     '--backend', backend, '--block-size', '64', '--theta', '.5', '--steps', '4',
                     '--output', recording], smoke / (backend + '.log'), source, 120, status['commands'])
            result = execute([run / 'build/nbody_recording_inspect', recording],
                             smoke / (backend + '-reader.log'), source, 120, status['commands'])
            m = json.loads(result)
            sidecar = load(str(recording) + '.run.json')
            if m['frames'] != 3 or m['particles'] != 65 or m['last_step'] != 4 or m['backend'] != backend or not m['finite']:
                raise RuntimeError('Production recording/reader roundtrip failed: ' + backend)
            if sidecar['backend'] != backend or sidecar['theta'] != .5 or sidecar['block_size'] != 64:
                raise RuntimeError('Recording run settings missing')
        # Preserve and check the upstream's newly added milky_way path.
        recording = smoke / 'milky_way-cuda-bh.nbody'
        execute([run / 'build/nbody_simulate', '--config', 'experiments/configs/gpu_smoke.json',
                 '--scenario', 'milky_way', '--backend', 'cuda-bh', '--theta', '.5', '--block-size', '64',
                 '--steps', '4', '--output', recording], smoke / 'milky_way-cuda-bh.log', source, 120, status['commands'])
        result = execute([run / 'build/nbody_recording_inspect', recording],
                         smoke / 'milky_way-reader.log', source, 120, status['commands'])
        if json.loads(result)['frames'] != 3:
            raise RuntimeError('milky_way GPU recording check failed')
        status.update(status='complete', complete=True, binary_sha256=sha(binary),
                      config_sha256=sha(run / 'config.json'),
                      source_manifest_sha256=sha(source / 'GPU_SOURCE_MANIFEST.json'))
    except Exception as e:
        status.update(status='failed', error=repr(e))
    finally:
        status['ended_utc'] = now()
        save(run / 'build_status.json', status)
    if not status['complete']:
        raise RuntimeError(status['error'])
    print('BUILD_AND_GPU_INTEGRATION_GATE_PASSED', flush=True)


def session(run, index):
    c = validate_config(load(run / 'config.json'))
    if not 0 <= index < c['sessions']:
        raise ValueError('Session index outside the frozen plan')
    directory = run / 'sessions' / ('session-' + str(index))
    directory.mkdir(parents=True, exist_ok=False)
    status = dict(session=index, status='running', complete=False, started_utc=now(), units={})
    telemetry = None
    handles = []
    try:
        b = load(run / 'build_status.json')
        if not b.get('complete'):
            raise RuntimeError('BUILD/VALIDATION GATE FAILED: no performance runs started')
        binary = run / 'build/nbody_gpu_recheck'
        if sha(binary) != b['binary_sha256'] or sha(run / 'config.json') != b['config_sha256']:
            raise RuntimeError('Binary/config changed after validation')
        if sha(run / 'source/GPU_SOURCE_MANIFEST.json') != b['source_manifest_sha256']:
            raise RuntimeError('Source manifest changed after validation')
        verify_manifest(run / 'source')
        status.update(environment=environment(), binary_sha256=b['binary_sha256'], config_sha256=b['config_sha256'])
        save(directory / 'status.json', status)
        stream = (directory / 'telemetry.csv').open('w', encoding='utf-8')
        err = (directory / 'telemetry.stderr.txt').open('w', encoding='utf-8')
        handles += [stream, err]
        telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory', '--format=csv', '--loop-ms=2000'], stdout=stream, stderr=err)
        started = time.monotonic()
        for u in c['units']:
            if time.monotonic() - started >= c['session_budget_seconds']:
                raise RuntimeError('Session budget reached; unstarted units remain missing, not zero-valued results')
            folder = directory / 'units' / u['id']
            folder.mkdir(parents=True, exist_ok=False)
            receipt = dict(unit=u, status='running', bench_status='not_started', accuracy_status='not_required' if index else 'not_started', commands=[], started_utc=now(),
                           binary_sha256=b['binary_sha256'], config_sha256=b['config_sha256'])
            try:
                if (folder / 'status.json').exists():
                    raise RuntimeError('Unit already has output; use a NEW run directory to preserve previous evidence')
                save(folder / 'status.json', receipt)
                args = [binary, '--mode', 'bench', '--counts', str(u['particles']), '--scenario', u['scenario'],
                        '--cases', ','.join(u['cases']), '--reps', str(c['repetitions']),
                        '--min-ms', str(c['min_timed_ms']), '--warm-ms', str(c['warm_ms']),
                        '--batch-steps', str(c['batch_steps']), '--order-seed', str(c['order_seed'] + index),
                        '--output', folder / 'bench.csv']
                text = execute(args, folder / 'bench.log', run / 'source', c['unit_timeout_seconds'], receipt['commands'])
                rows = validate_bench(folder / 'bench.csv', u, c)
                if 'COMPLETE samples=' not in text or 'actual_minimum_enforced=true' not in text:
                    raise RuntimeError('Missing benchmark completion marker')
                receipt.update(bench_status='complete', bench_rows=len(rows), bench_sha256=sha(folder / 'bench.csv'))
                save(folder / 'status.json', receipt)
                # Reference accuracy is deterministic and only needed once,
                # but is attached to matching scene/N/production binary.
                if index == 0:
                    text = execute([binary, '--mode', 'accuracy', '--counts', str(u['particles']),
                                    '--scenario', u['scenario'], '--cases', ','.join(x for x in u['cases'] if x.startswith('bh:')),
                                    '--samples', str(c['samples']), '--output', folder / 'accuracy.csv'],
                                   folder / 'accuracy.log', run / 'source', c['unit_timeout_seconds'], receipt['commands'])
                    accuracy_rows = validate_accuracy(folder / 'accuracy.csv', u, c)
                    if 'COMPLETE accuracy:' not in text:
                        raise RuntimeError('Missing accuracy completion marker')
                    receipt.update(accuracy_status='complete', accuracy_rows=len(accuracy_rows), accuracy_sha256=sha(folder / 'accuracy.csv'))
                receipt['status'] = 'complete'
            except Exception as e:
                receipt.update(status='failed', error=repr(e))
                print('UNIT_FAILED', u['id'], repr(e), flush=True)
            finally:
                receipt['ended_utc'] = now()
                save(folder / 'status.json', receipt)
                status['units'][u['id']] = receipt['status']
                save(directory / 'status.json', status)
            print('UNIT', index, u['id'], receipt['status'], flush=True)
        status['complete'] = all(v == 'complete' for v in status['units'].values()) and len(status['units']) == len(c['units'])
        status['status'] = 'complete' if status['complete'] else 'failed'
    except Exception as e:
        status.update(status='failed', error=repr(e))
    finally:
        if telemetry is not None:
            telemetry.terminate()
            try:
                telemetry.wait(timeout=10)
            except subprocess.TimeoutExpired:
                telemetry.kill()
                telemetry.wait(timeout=10)
        for h in handles:
            h.close()
        status['ended_utc'] = now()
        save(directory / 'status.json', status)
    if not status['complete']:
        raise RuntimeError('Session incomplete: inspect ' + str(directory / 'status.json'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--stage', required=True, choices=['build', 'session', 'collect'])
    p.add_argument('--session', type=int, default=0)
    a = p.parse_args()
    run = Path(a.run).resolve()
    if a.stage in ['build', 'session'] and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU stages must run inside a Slurm allocation; use submit_gpu_recheck.py --submit')
    if a.stage == 'build':
        build(run)
    elif a.stage == 'session':
        session(run, a.session)
    else:
        from collect_gpu_recheck import collect
        if not collect(run)['complete']:
            raise RuntimeError('Collection found incomplete/failed units; inspect analysis/STATUS.json')


if __name__ == '__main__':
    main()
