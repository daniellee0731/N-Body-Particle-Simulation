import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import contextlib
import io
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from gpu_recheck_common import load, save, sha, job_id, plan, validate_bench, validate_accuracy
from collect_gpu_recheck import collect, paired_ratios
import submit_gpu_recheck


def write(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.c = copy.deepcopy(load(ROOT / 'experiments/configs/gpu_recheck_focus.json'))
        self.c['sessions'] = 2
        self.c['repetitions'] = 2
        self.u = self.c['units'][0]
        self.u['cases'] = ['orig-naive:256:0', 'packed-tiled:128:0', 'bh:256:0.5']
        self.u['tuned_naive_case'] = 'orig-naive:256:0'
        self.u['primary_direct_case'] = 'packed-tiled:128:0'
        self.c['units'] = [self.u]
        save(self.root / 'config.json', self.c)

    def tearDown(self):
        self.temp.cleanup()

    def rows(self):
        result = []
        for round in [1, 2]:
            for label, ms in zip(self.u['cases'], [10, 5, 2]):
                v, b, t = label.split(':')
                result.append(dict(sequence=len(result)+1, round=round, particles=8192, scenario='plummer', case=label,
                    variant=v, block=int(b), theta=float(t), steps_per_batch=4, pilot_batches=1000,
                    batches=1000, timed_steps=4000, timed_wall_ms=4000*ms, minimum_timed_ms=1000,
                    wall_ms=ms, build_ms=0, force_ms=.8*ms, integration_ms=.1*ms, gpu_ms=.9*ms, order_seed=1))
        return result

    def fake_run(self):
        save(self.root / 'build_status.json', dict(complete=True, binary_sha256='test-binary', config_sha256=sha(self.root / 'config.json')))
        for i in range(2):
            d = self.root / 'sessions' / ('session-'+str(i))
            unit = d / 'units' / self.u['id']
            unit.mkdir(parents=True)
            save(d / 'status.json', dict(complete=True, environment=dict(host='CPU-only-synthetic-fixture')))
            write(unit / 'bench.csv', self.rows())
            receipt = dict(status='complete', bench_status='complete', bench_sha256=sha(unit / 'bench.csv'),
                binary_sha256='test-binary', config_sha256=sha(self.root / 'config.json'), accuracy_status='not_required')
            if i == 0:
                rows = [dict(particles=8192, scenario='plummer', theta=.5, block=256, sampled_targets=256,
                    nrms_force_error=.01, median_relative_error=.005, p95_relative_error=.02, max_relative_error=.03)]
                write(unit / 'accuracy.csv', rows)
                receipt.update(accuracy_status='complete', accuracy_sha256=sha(unit / 'accuracy.csv'))
            save(unit / 'status.json', receipt)

    def test_slurm_banner(self):
        self.assertEqual(job_id('Welcome to Lonestar6\nChecking TRA25006...OK\n3605221\n'), '3605221')
        self.assertEqual(job_id('Submitted batch job 12345\n'), '12345')
        self.assertEqual(job_id('12345;lonestar6\n'), '12345')
        for bad in ['No ID', '123\n456\n']:
            with self.assertRaises(RuntimeError):
                job_id(bad)

    def test_plan_no_claimed_gpu_results(self):
        p = plan(self.c)
        self.assertEqual(p['timing_samples'], 12)
        self.assertIn('not been measured', p['status'])

    def test_reject_short_actual_sample(self):
        r = self.rows()
        r[0]['timed_wall_ms'] = 999
        r[0]['wall_ms'] = 999/4000
        write(self.root / 'bench.csv', r)
        with self.assertRaisesRegex(ValueError, 'minimum'):
            validate_bench(self.root / 'bench.csv', self.u, self.c)

    def test_reject_duplicate_round(self):
        r = self.rows()
        r[-1] = r[2]
        write(self.root / 'bench.csv', r)
        with self.assertRaises(ValueError):
            validate_bench(self.root / 'bench.csv', self.u, self.c)

    def test_pairing_is_within_round(self):
        r = self.rows()
        self.assertEqual(paired_ratios(r, 'orig-naive:256:0', 'packed-tiled:128:0'), [2., 2.])

    def test_complete_collection_no_numpy(self):
        self.fake_run()
        status = collect(self.root)
        self.assertTrue(status['complete'])
        self.assertEqual(status['benchmark_samples'], 12)
        self.assertEqual(status['accuracy_settings'], 1)
        with (self.root / 'analysis/ACROSS_SESSIONS.csv').open() as f:
            rows = list(csv.DictReader(f))
        q = next(r for r in rows if r['baseline']=='packed-tiled:128:0' and r['candidate']=='bh:256:0.5')
        self.assertEqual(float(q['median_of_session_speedups']), 2.5)
        self.assertEqual(float(q['initial_force_nrms_pct']), 1.)
        self.assertEqual(int(q['sessions_observed']), 2)

    def test_missing_units_do_not_become_zero_runtime(self):
        self.assertFalse(collect(self.root)['complete'])
        self.assertEqual((self.root / 'analysis/BENCH_RAW.csv').read_text(), '')

    def test_changed_csv_is_rejected(self):
        self.fake_run()
        f = self.root / 'sessions/session-1/units' / self.u['id'] / 'bench.csv'
        f.write_text(f.read_text()+'\n')
        s = collect(self.root)
        self.assertFalse(s['complete'])
        self.assertEqual(s['benchmark_samples'], 6)

    def test_changed_config_invalidates_build_gate(self):
        self.fake_run()
        self.c['warm_ms'] = 999
        save(self.root / 'config.json', self.c)
        self.assertFalse(collect(self.root)['complete'])

    def test_submission_chain_and_banner_journal(self):
        destination = self.root / 'new-submission'
        counter = []
        def fake_run(command, **kwargs):
            counter.append(command)
            return types.SimpleNamespace(returncode=0, stdout='Welcome to Lonestar6\n{}\n'.format(70000+len(counter)), stderr='')
        with mock.patch.object(sys, 'argv', ['submit_gpu_recheck.py', '--out', str(destination), '--submit']), \
             mock.patch.object(submit_gpu_recheck, 'verify_manifest'), \
             mock.patch.object(submit_gpu_recheck, 'source_files', return_value=[Path('CMakeLists.txt'), Path('scripts/tacc_gpu_recheck.sbatch')]), \
             mock.patch.object(submit_gpu_recheck.shutil, 'which', return_value='fake-sbatch'), \
             mock.patch.object(submit_gpu_recheck.subprocess, 'run', side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
            submit_gpu_recheck.main()
        journal = load(destination / 'submission.json')
        self.assertEqual(journal['jobs'], dict(build='70001', session='70002', collect='70003'))
        self.assertIn('afterany:70001', counter[1])
        self.assertIn('0-2%1', counter[1])
        self.assertIn('afterany:70002', counter[2])
        self.assertTrue((destination / 'source/GPU_SOURCE_MANIFEST.json').is_file())

    def test_unknown_submitted_job_id_preserves_stdout(self):
        destination = self.root / 'partial-submission'
        with mock.patch.object(sys, 'argv', ['submit_gpu_recheck.py', '--out', str(destination), '--submit']), \
             mock.patch.object(submit_gpu_recheck, 'verify_manifest'), \
             mock.patch.object(submit_gpu_recheck, 'source_files', return_value=[Path('CMakeLists.txt')]), \
             mock.patch.object(submit_gpu_recheck.shutil, 'which', return_value='fake-sbatch'), \
             mock.patch.object(submit_gpu_recheck.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='unexpected successful response', stderr='')) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                submit_gpu_recheck.main()
        self.assertEqual(run.call_count, 1)
        self.assertIn('partial submission', load(destination / 'submission.json')['state'])
        self.assertEqual((destination / 'submission_logs/build.stdout.txt').read_text(), 'unexpected successful response')

    def test_check_only_submits_no_performance_jobs(self):
        destination = self.root / 'check-only'
        with mock.patch.object(sys, 'argv', ['submit_gpu_recheck.py', '--out', str(destination), '--check-only', '--submit']), \
             mock.patch.object(submit_gpu_recheck, 'verify_manifest'), \
             mock.patch.object(submit_gpu_recheck, 'source_files', return_value=[Path('CMakeLists.txt'),Path('scripts/tacc_gpu_recheck.sbatch')]), \
             mock.patch.object(submit_gpu_recheck.shutil, 'which', return_value='fake-sbatch'), \
             mock.patch.object(submit_gpu_recheck.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0,stdout='70001\n',stderr='')) as run, contextlib.redirect_stdout(io.StringIO()):
            submit_gpu_recheck.main()
        self.assertEqual(run.call_count,1)
        self.assertEqual(load(destination/'submission.json')['jobs'],{'build':'70001'})
        self.assertTrue(load(destination/'submission.json')['check_only'])
        self.assertEqual(load(destination/'plan.json')['timing_samples'],0)

    def test_snapshot_contains_moved_files_and_excludes_results(self):
        from gpu_recheck_common import source_files
        files={p.as_posix() for p in source_files(ROOT)}
        self.assertIn('src/apps/gpu_recheck.cpp',files)
        self.assertIn('scripts/tacc_gpu_recheck.sbatch',files)
        self.assertIn('experiments/configs/gpu_recheck_focus.json',files)
        self.assertFalse(any(p.startswith('experiments/results/') for p in files))

    def test_existing_run_not_overwritten(self):
        with mock.patch.object(sys, 'argv', ['submit_gpu_recheck.py', '--out', str(self.root), '--submit']), \
             mock.patch.object(submit_gpu_recheck, 'verify_manifest'), \
             mock.patch.object(submit_gpu_recheck.shutil, 'which', return_value='fake-sbatch'), \
             mock.patch.object(submit_gpu_recheck.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileExistsError):
                submit_gpu_recheck.main()
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
