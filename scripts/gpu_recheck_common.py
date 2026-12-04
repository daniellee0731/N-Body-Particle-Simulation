"""Standard-library-only helpers. No GPU work during planning or collection."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job_id(stdout):
    # TACC prints a welcome/allocation banner even with --parsable.
    ids = []
    for line in stdout.splitlines():
        m = re.fullmatch(r'\s*(?:Submitted batch job\s+)?([0-9]+)(?:;[\w.-]+)?\s*', line)
        if m:
            ids.append(m.group(1))
    if len(ids) != 1:
        raise RuntimeError('Expected exactly one Slurm job ID; inspect saved submission stdout before resubmitting')
    return ids[0]


def source_files(root):
    root = Path(root)
    roots = ['include', 'src', 'scripts', 'tests', 'experiments/configs', 'experiments/recordings']
    result = []
    for rel in roots:
        directory = root / rel
        if not directory.exists():
            continue
        for p in directory.rglob('*'):
            if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts:
                continue
            if p.suffix.lower() not in {'.h', '.hpp', '.cpp', '.cu', '.cuh', '.py', '.sh', '.slurm', '.sbatch', '.json', '.md', '.txt', '.ps1', '.csv'}:
                continue
            if p.name.endswith('.before-validation-fix-20261122'):
                continue
            result.append(p.relative_to(root))
    for name in ['CMakeLists.txt', '.gitignore', '.clang-format', 'README.md']:
        if (root / name).is_file():
            result.append(Path(name))
    return sorted(set(result), key=lambda p: p.as_posix())


def verify_manifest(root):
    root = Path(root)
    manifest = load(root / 'GPU_SOURCE_MANIFEST.json')
    for rel, expected in manifest['files'].items():
        target = (root / rel).resolve()
        if root.resolve() not in target.parents:
            raise RuntimeError('Manifest path escapes source directory')
        if sha(target) != expected:
            raise RuntimeError('Source checksum mismatch: ' + rel)
    return manifest


def validate_config(c):
    if not c['units'] or c['sessions'] < 1 or c['repetitions'] < 2 or not math.isfinite(c['min_timed_ms']) or c['min_timed_ms'] < 1000 or c['batch_steps'] != 4:
        raise ValueError('Confirmation requires fixed K=4, >=2 rounds, >=1000 actual timed ms')
    if not math.isfinite(c['warm_ms']) or c['warm_ms'] < 0 or c['unit_timeout_seconds'] < 1:
        raise ValueError('Invalid warmup or timeout')
    if c['physics'] != dict(seed=42, gravity=1.0, softening=.05, timestep=.001, integrator='semi-implicit-euler'):
        raise ValueError('Executable and configuration physics settings disagree')
    ids = set()
    for u in c['units']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', u['id']) or u['id'] in ids:
            raise ValueError('Unsafe or duplicate unit ID')
        ids.add(u['id'])
        if u['scenario'] not in ['plummer', 'disk', 'collapse'] or not 1 <= u['particles'] <= 1048576:
            raise ValueError('Invalid scenario/count')
        if len(set(u['cases'])) != len(u['cases']):
            raise ValueError('Duplicate cases')
        for label in u['cases']:
            v, b, theta = label.split(':')
            if v not in ['orig-naive', 'orig-tiled', 'packed-naive', 'packed-tiled', 'branchless', 'fused', 'bh'] or int(b) not in [64, 128, 256, 512]:
                raise ValueError('Unsupported focused case')
            if float(theta) < 0 or not math.isfinite(float(theta)) or (v != 'bh' and float(theta) != 0):
                raise ValueError('Invalid theta')
        for label in ['orig-naive:256:0', u['primary_direct_case'], u['tuned_naive_case']]:
            if label not in u['cases']:
                raise ValueError('Missing declared reference case: ' + label)
    return c


def plan(c):
    validate_config(c)
    cases = sum(len(u['cases']) for u in c['units'])
    return dict(status='PREPARATION ONLY: new GPU results have not been measured',
                allocations=c['sessions'], units_per_allocation=len(c['units']),
                settings_per_allocation=cases,
                timing_samples=c['sessions'] * c['repetitions'] * cases,
                initial_accuracy_settings=sum(sum(x.startswith('bh:') for x in u['cases']) for u in c['units']),
                minimum_requested_timed_seconds=c['sessions'] * c['repetitions'] * cases * c['min_timed_ms'] / 1000,
                note='Not total job runtime: warmup, reset, untimed steps, calibration and batch overshoot add time. Separate allocations may reuse the same GPU UUID.')


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate_bench(path, u, c):
    rows = csv_rows(path)
    if len(rows) != len(u['cases']) * c['repetitions']:
        raise ValueError('Missing/extra benchmark rows')
    seen = set()
    for r in rows:
        key = (r['case'], int(r['round']))
        if key in seen or r['case'] not in u['cases'] or not 1 <= key[1] <= c['repetitions']:
            raise ValueError('Duplicate or unexpected paired sample')
        seen.add(key)
        variant, block, theta = r['case'].split(':')
        if r['variant'] != variant or int(r['block']) != int(block) or float(r['theta']) != float(theta):
            raise ValueError('Case metadata mismatch')
        if int(r['particles']) != u['particles'] or r['scenario'] != u['scenario']:
            raise ValueError('Scenario/count mismatch')
        steps = int(r['timed_steps'])
        if steps != c['batch_steps'] * int(r['batches']) or int(r['steps_per_batch']) != c['batch_steps'] or steps < 1:
            raise ValueError('Fixed trajectory length changed')
        for name in ['timed_wall_ms', 'wall_ms', 'build_ms', 'force_ms', 'integration_ms', 'gpu_ms']:
            if not math.isfinite(float(r[name])) or float(r[name]) < 0:
                raise ValueError('Nonfinite/negative timing')
        if float(r['wall_ms']) <= 0 or float(r['timed_wall_ms']) < c['min_timed_ms'] or float(r['minimum_timed_ms']) != c['min_timed_ms']:
            raise ValueError('Sample did not actually reach the minimum timed duration')
        if not math.isclose(float(r['wall_ms']), float(r['timed_wall_ms']) / steps, rel_tol=1e-10):
            raise ValueError('Average time denominator mismatch')
    return rows


def validate_accuracy(path, u, c):
    rows = csv_rows(path)
    expected = {(int(s.split(':')[1]), float(s.split(':')[2])) for s in u['cases'] if s.startswith('bh:')}
    got = set()
    for r in rows:
        key = (int(r['block']), float(r['theta']))
        if key in got or key not in expected or int(r['particles']) != u['particles'] or r['scenario'] != u['scenario']:
            raise ValueError('Accuracy grid mismatch')
        got.add(key)
        if int(r['sampled_targets']) != min(c['samples'], u['particles']):
            raise ValueError('Wrong reference sample count')
        for k in ['nrms_force_error', 'median_relative_error', 'p95_relative_error', 'max_relative_error']:
            if not math.isfinite(float(r[k])) or float(r[k]) < 0:
                raise ValueError('Invalid accuracy value')
        if not float(r['median_relative_error']) <= float(r['p95_relative_error']) <= float(r['max_relative_error']):
            raise ValueError('Inconsistent error quantiles')
    if got != expected:
        raise ValueError('Incomplete accuracy output')
    return rows
