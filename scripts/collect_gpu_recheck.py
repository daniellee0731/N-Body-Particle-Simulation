#!/usr/bin/env python3
"""Collect partial or complete results without NumPy, plotting imports, or GPU."""
import argparse
import collections
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from gpu_recheck_common import load, save, sha, validate_config, validate_bench, validate_accuracy


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8')
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quantile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q
    i = int(x)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (x - i)


def paired_ratios(rows, baseline, candidate):
    a = {int(r['round']): float(r['wall_ms']) for r in rows if r['case'] == candidate}
    b = {int(r['round']): float(r['wall_ms']) for r in rows if r['case'] == baseline}
    if not a or set(a) != set(b):
        raise ValueError('Missing paired rounds')
    return [b[k] / a[k] for k in sorted(a)]


def interval(ratios, seed):
    rng = random.Random(seed)
    boot = [statistics.median([rng.choice(ratios) for _ in ratios]) for _ in range(5000)]
    return quantile(boot, .025), quantile(boot, .975)


def collect(run):
    run = Path(run)
    c = validate_config(load(run / 'config.json'))
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    b = load(run / 'build_status.json') if (run / 'build_status.json').exists() else {}
    if b.get('complete') and b.get('config_sha256') != sha(run / 'config.json'):
        b = dict(b, complete=False, error='Frozen configuration changed after build validation')
    all_rows, all_errors, statuses, summaries, speedups = [], [], [], [], []
    environments = {}
    sessions_complete = True
    for index in range(c['sessions']):
        d = run / 'sessions' / ('session-' + str(index))
        ss = load(d / 'status.json') if (d / 'status.json').exists() else {}
        environments[index] = ss.get('environment', {})
        sessions_complete = sessions_complete and ss.get('complete', False)
        for u in c['units']:
            folder = d / 'units' / u['id']
            s = load(folder / 'status.json') if (folder / 'status.json').exists() else {}
            entry = dict(session=index, unit=u['id'], status=s.get('status', 'missing'),
                         benchmark='missing', accuracy='not_required' if index else 'missing', error=s.get('error', ''))
            rows = []
            try:
                if s.get('bench_status') == 'complete':
                    if not b.get('complete') or s.get('binary_sha256') != b.get('binary_sha256') or s.get('config_sha256') != b.get('config_sha256'):
                        raise ValueError('Unit provenance does not match validated build')
                    if sha(folder / 'bench.csv') != s['bench_sha256']:
                        raise ValueError('Benchmark CSV hash changed')
                    rows = validate_bench(folder / 'bench.csv', u, c)
                    entry['benchmark'] = 'complete'
                    for r in rows:
                        all_rows.append(dict(session=index, unit=u['id'], host=environments[index].get('host', ''), **r))
                    for case in u['cases']:
                        q = [r for r in rows if r['case'] == case]
                        times = [float(r['wall_ms']) for r in q]
                        summaries.append(dict(session=index, unit=u['id'], scenario=u['scenario'], particles=u['particles'], case=case,
                                              samples=len(times), median_wall_ms=statistics.median(times),
                                              min_wall_ms=min(times), max_wall_ms=max(times),
                                              cv_pct=statistics.stdev(times) / statistics.mean(times) * 100,
                                              median_gpu_ms=statistics.median(float(r['gpu_ms']) for r in q),
                                              median_build_ms=statistics.median(float(r['build_ms']) for r in q),
                                              median_force_ms=statistics.median(float(r['force_ms']) for r in q),
                                              median_integration_ms=statistics.median(float(r['integration_ms']) for r in q),
                                              minimum_actual_timed_ms=min(float(r['timed_wall_ms']) for r in q)))
                    baselines = list(dict.fromkeys(['orig-naive:256:0', u['tuned_naive_case'], u['primary_direct_case']]))
                    for baseline in baselines:
                        for case in u['cases']:
                            if case == baseline:
                                continue
                            ratios = paired_ratios(rows, baseline, case)
                            label = str(index) + u['id'] + baseline + case
                            seed = int(hashlib.sha256(label.encode()).hexdigest()[:12], 16)
                            lo, hi = interval(ratios, seed)
                            speedups.append(dict(session=index, unit=u['id'], scenario=u['scenario'], particles=u['particles'],
                                                 baseline=baseline, candidate=case, pairs=len(ratios),
                                                 median_paired_speedup=statistics.median(ratios), ci95_low=lo, ci95_high=hi,
                                                 faster_pairs=sum(x > 1 for x in ratios),
                                                 baseline_role='predeclared direct' if baseline == u['primary_direct_case'] else 'naive control'))
                if index == 0 and s.get('accuracy_status') == 'complete':
                    if not b.get('complete') or s.get('binary_sha256') != b.get('binary_sha256') or s.get('config_sha256') != b.get('config_sha256'):
                        raise ValueError('Accuracy provenance mismatch')
                    if sha(folder / 'accuracy.csv') != s['accuracy_sha256']:
                        raise ValueError('Accuracy CSV hash changed')
                    error_rows = validate_accuracy(folder / 'accuracy.csv', u, c)
                    entry['accuracy'] = 'complete'
                    for r in error_rows:
                        all_errors.append(dict(session=index, unit=u['id'], **r))
            except Exception as e:
                entry.update(status='invalid', error=repr(e))
            statuses.append(entry)

    # Each session contributes ONE summary value; do not pretend 30 paired
    # rounds from 3 allocations are 30 independent hardware sessions.
    across = []
    grouped = collections.defaultdict(list)
    for r in speedups:
        grouped[(r['unit'], r['baseline'], r['candidate'])].append(r)
    errors = {(r['unit'], float(r['theta'])): r for r in all_errors}
    for (unit, baseline, candidate), rows in grouped.items():
        medians = [r['median_paired_speedup'] for r in rows]
        error = errors.get((unit, float(candidate.split(':')[2]))) if candidate.startswith('bh:') else None
        across.append(dict(unit=unit, scenario=rows[0]['scenario'], particles=rows[0]['particles'], baseline=baseline, candidate=candidate,
                           sessions_observed=len(rows), sessions_planned=c['sessions'],
                           median_of_session_speedups=statistics.median(medians), min_session_speedup=min(medians), max_session_speedup=max(medians),
                           sessions_median_faster=sum(x > 1 for x in medians),
                           sessions_pointwise_ci_above_one=sum(r['ci95_low'] > 1 for r in rows),
                           initial_force_nrms_pct=100 * float(error['nrms_force_error']) if error else '',
                           initial_force_p95_pct=100 * float(error['p95_relative_error']) if error else ''))

    complete = bool(b.get('complete')) and sessions_complete and all(
        x['benchmark'] == 'complete' and x['accuracy'] in ['complete', 'not_required'] and x['status'] == 'complete' for x in statuses)
    result = dict(complete=complete, build_gate_passed=bool(b.get('complete')), sessions_planned=c['sessions'],
                  unit_status_counts=dict(collections.Counter(x['status'] for x in statuses)),
                  benchmark_samples=len(all_rows), accuracy_settings=len(all_errors),
                  all_included_samples_reach_actual_minimum=all(float(r['timed_wall_ms']) >= c['min_timed_ms'] for r in all_rows) if all_rows else None,
                  gpu_results='NEW measured results' if all_rows else 'NO GPU RESULTS COLLECTED',
                  note='Empty/missing output is never interpreted as zero runtime. No NumPy dependency.')
    write_csv(out / 'BENCH_RAW.csv', all_rows)
    write_csv(out / 'BENCH_SUMMARY.csv', summaries)
    write_csv(out / 'ACCURACY.csv', all_errors)
    write_csv(out / 'SESSION_PAIRED_SPEEDUP.csv', speedups)
    write_csv(out / 'ACROSS_SESSIONS.csv', across)
    write_csv(out / 'UNIT_STATUS.csv', statuses)
    save(out / 'ENVIRONMENTS.json', environments)
    save(out / 'STATUS.json', result)
    text = ['# GPU confirmation results', '', 'COMPLETE' if complete else 'INCOMPLETE - inspect UNIT_STATUS.csv', '',
            json.dumps(result, indent=2), '',
            'Wall time includes synchronous production physics updates and per-step BH tree construction. Allocation, upload/reset, warmup, readback, recording and rendering are excluded.',
            'Fused force_ms includes integration; its integration_ms is residual event-span time, not a second kernel. In SolverTimings, treeBuildSeconds/forceTraversalSeconds are parts of forceSeconds, not extra totals.',
            'Every batch resets the same initial state, runs 2 untimed steps, then K=4 timed steps. Actual accumulated timing must reach at least 1000 ms per sample.',
            'Candidates and BH share scenario/N/round/allocation in this confirmation. Primary references were frozen before new measurements; see config.json.',
            'SESSION_PAIRED_SPEEDUP: within-allocation median time ratios and pointwise percentile bootstrap intervals (5000 resamples). >1 is faster. No multiple-comparison correction.',
            'ACROSS_SESSIONS: one paired-ratio median per independent allocation, then median/min/max across allocations. Separate allocations may reuse the same physical GPU. No pooled 30-round hardware-independent confidence interval.',
            'BH error: 256 sampled targets on the INITIAL snapshot vs independent CPU FP64 all-source summation. Performance measures steps 3-6. This is not a per-step or long-term accuracy bound.',
            'New production integration/strict-minimum protocol differs from the old sweep. Treat this as independent confirmation, not extra interchangeable repetitions of the old data.', '',
            '| Unit | Baseline | Candidate | Sessions | Median speedup | Session range | Initial NRMS % |',
            '|---|---|---|---|---|---|---|']
    primary = {u['id']: u['primary_direct_case'] for u in c['units']}
    for r in across:
        if r['baseline'] == primary[r['unit']] and r['candidate'].startswith('bh:'):
            text.append('|{unit}|{baseline}|{candidate}|{sessions_observed}|{median_of_session_speedups:.3f}x|{min_session_speedup:.3f}-{max_session_speedup:.3f}|{initial_force_nrms_pct}|'.format(**r))
    (out / 'REPORT.md').write_text('\n\n'.join(text[:13]) + '\n' + '\n'.join(text[13:]) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    a = p.parse_args()
    if not collect(Path(a.run).resolve())['complete']:
        raise SystemExit(2)
