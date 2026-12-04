"""CPU-only analysis of downloaded v2 confirmation CSVs; no CUDA execution."""
from pathlib import Path
import argparse, csv, json, hashlib, statistics, collections, math
from datetime import datetime, timezone


ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description='Analyze the completed 5790-sample A100 v2 dataset; no CUDA calls.')
parser.add_argument('--input',type=Path,default=ROOT/'experiments/results/gpu/confirmation/raw')
parser.add_argument('--output',type=Path,default=ROOT/'build/gpu-analysis')
parser.add_argument('--config',type=Path,default=ROOT/'experiments/results/gpu/confirmation/provenance/MEASUREMENT_PREPARED_CONFIG.json')
args=parser.parse_args()
source=args.input.resolve();out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True);tables=out/'tables';tables.mkdir(exist_ok=True)
def read(name):
    with (source/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (tables/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def med(x):return float(statistics.median(x))
def near(a,b):return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
raw=read('BENCH_RAW');summ=read('BENCH_SUMMARY');pairs=read('SESSION_PAIRED_SPEEDUP');across=read('ACROSS_SESSIONS');acc=read('ACCURACY');units=read('UNIT_STATUS')
env=json.loads((source/'ENVIRONMENTS.json').read_text(encoding='utf-8-sig'))
status=json.loads((source/'STATUS.json').read_text(encoding='utf-8-sig'))
config=json.loads(args.config.read_text(encoding='utf-8-sig'))
scenes=['plummer','disk','collapse'];thetas=[.375,.5,.75];sessions=[0,1,2]
ns={s:sorted({int(r['particles']) for r in raw if r['scenario']==s}) for s in scenes}
plan={u['id']:u for u in config['units']}
checks=[]
def check(label,ok):
    checks.append(dict(check=label,passed=bool(ok)))
    if not ok:raise RuntimeError('Failed audit: '+label)
check('complete downloaded status',status['complete'] and status['build_gate_passed'])
check('row counts',len(raw)==5790 and len(summ)==579 and len(acc)==51 and len(units)==51)
check('all unit statuses complete',all(r['status']=='complete' and r['benchmark']=='complete' for r in units))
groups=collections.defaultdict(list)
for r in raw:
    key=(int(r['session']),r['unit'],r['case']);groups[key].append(r)
    check('sample time/steps '+str(r['session'])+'-'+r['unit']+'-'+r['sequence'],
       float(r['timed_wall_ms'])>=1000 and int(r['steps_per_batch'])==4 and int(r['timed_steps'])==4*int(r['batches']) and near(r['wall_ms'],float(r['timed_wall_ms'])/int(r['timed_steps'])))
for s in sessions:
    for unit,u in plan.items():
        actual={key[2] for key in groups if key[:2]==(s,unit)}
        check('matches prepared case grid '+str(s)+unit,actual==set(u['cases']))
        for case in actual:check('10 distinct rounds '+str(s)+unit+case,{int(x['round']) for x in groups[s,unit,case]}==set(range(1,11)) and len(groups[s,unit,case])==10)
for r in summ:
    key=(int(r['session']),r['unit'],r['case']);g=groups[key]
    check('median '+str(key),near(r['median_wall_ms'],med(float(x['wall_ms']) for x in g)))
def ratios(s,u,b,c):
    a={int(x['round']):float(x['wall_ms']) for x in groups[s,u,c]};base={int(x['round']):float(x['wall_ms']) for x in groups[s,u,b]}
    return [base[k]/a[k] for k in sorted(a)]
for r in pairs:
    x=ratios(int(r['session']),r['unit'],r['baseline'],r['candidate'])
    check('paired median '+str(r['session'])+r['unit']+r['baseline']+r['candidate'],near(r['median_paired_speedup'],med(x)) and int(r['faster_pairs'])==sum(v>1 for v in x))
for r in across:
    q=[x for x in pairs if all(x[k]==r[k] for k in ['unit','baseline','candidate'])]
    x=[float(v['median_paired_speedup']) for v in q]
    check('across sessions '+r['unit']+r['baseline']+r['candidate'],len(q)==3 and near(r['median_of_session_speedups'],med(x)) and near(r['min_session_speedup'],min(x)) and near(r['max_session_speedup'],max(x)))
for r in acc:
    check('finite accuracy '+r['unit']+r['theta'],int(r['sampled_targets'])==256 and all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ['nrms_force_error','median_relative_error','p95_relative_error','max_relative_error']))
def unit(s,n):return s+'_N'+str(n)
def tr(s,n,c):
    return [float(r['median_wall_ms']) for r in summ if r['scenario']==s and int(r['particles'])==n and r['case']==c]
def timing(s,n,c):return med(tr(s,n,c))
def error(s,n,t):return next(r for r in acc if r['scenario']==s and int(r['particles'])==n and float(r['theta'])==t)
def ar(s,n,b,c):
    return next(r for r in across if r['unit']==unit(s,n) and r['baseline']==b and r['candidate']==c)
def comparison(s,n,b,c):
    if b==c:return 1.,1.,1.
    vals=[med(ratios(i,unit(s,n),b,c)) for i in sessions]
    return med(vals),min(vals),max(vals)
def primary(s,n):return plan[unit(s,n)]['primary_direct_case']
def tuned(s,n):return plan[unit(s,n)]['tuned_naive_case']

environment=[]
for i,e in env.items():
    gpu=e['nvidia_smi'].splitlines()[1].split(', ')
    environment.append(dict(session=int(i),host=e['host'],gpu=gpu[0],gpu_uuid=gpu[1],driver=gpu[2],utc=e['utc']))
write('SESSION_HARDWARE.csv',environment)
uuids={r['gpu_uuid'] for r in environment}

exact=[];bh=[];abl=[];cross=[]
for s in scenes:
    for n in ns[s]:
        u=plan[unit(s,n)];candidates=[c for c in u['cases'] if not c.startswith('bh:')]
        best=min(candidates,key=lambda c:timing(s,n,c))
        m,lo,hi=comparison(s,n,tuned(s,n),best)
        exact.append(dict(scenario=s,particles=n,tuned_naive=tuned(s,n),tuned_naive_ms=timing(s,n,tuned(s,n)),
            observed_fastest_case=best,observed_fastest_ms=timing(s,n,best),median_session_paired_speedup=m,min_session_speedup=lo,max_session_speedup=hi,
            note='Fastest case is descriptive post-hoc, not an independently preselected winner'))
        for t in thetas:
            c='bh:256:'+str(t);r=ar(s,n,primary(s,n),c);e=error(s,n,t)
            bh.append(dict(scenario=s,particles=n,theta=t,primary_direct_case=primary(s,n),direct_ms=timing(s,n,primary(s,n)),BH_ms=timing(s,n,c),
                median_paired_speedup=float(r['median_of_session_speedups']),min_session_speedup=float(r['min_session_speedup']),max_session_speedup=float(r['max_session_speedup']),
                sessions_ci_above_one=int(r['sessions_pointwise_ci_above_one']),nrms_pct=100*float(e['nrms_force_error']),p95_pct=100*float(e['p95_relative_error']),max_relative_pct=100*float(e['max_relative_error'])))
        for name,b,c in [('original tiling','orig-naive:256:0','orig-tiled:256:0'),('packed design','orig-naive:256:0','packed-naive:256:0'),
                         ('tiling after packing','packed-naive:256:0','packed-tiled:256:0'),('remove self branch','packed-naive:256:0','branchless:256:0'),
                         ('fuse kernels','branchless:256:0','fused:256:0')]:
            m,lo,hi=comparison(s,n,b,c);abl.append(dict(scenario=s,particles=n,strategy=name,baseline=b,candidate=c,speedup=m,min_session_speedup=lo,max_session_speedup=hi))
    for t in thetas:
        q=[r for r in bh if r['scenario']==s and r['theta']==t]
        first=next((i for i,r in enumerate(q) if r['min_session_speedup']>1),None)
        cross.append(dict(scenario=s,theta=t,previous_tested_N=q[first-1]['particles'] if first is not None and first>0 else '',
            first_tested_N_faster_in_all_sessions=q[first]['particles'] if first is not None else '',
            first_speedup=q[first]['median_paired_speedup'] if first is not None else '',
            first_all_3_session_CIs_above_one=q[first]['sessions_ci_above_one']==3 if first is not None else '',
            note='Relative to predeclared direct. Only discrete observed crossing; no unique threshold claim.'))
write('EXACT_OVERVIEW.csv',exact);write('BH_SPEED_ERROR.csv',bh);write('MATCHED_BLOCK_ABLATIONS.csv',abl);write('OBSERVED_CROSSOVERS.csv',cross)

minimum=min(float(r['timed_wall_ms']) for r in raw)
audit=dict(created_utc=datetime.now(timezone.utc).isoformat(),input_directory=str(source),
    input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
    checks=len(checks),passed=sum(x['passed'] for x in checks),failures=[x for x in checks if not x['passed']],
    unique_gpu_uuids=len(uuids),timed_sample_min_ms=minimum,particles_by_scenario=ns,
    analysis_scope='CSV statistics independently checked; frozen remote source/config/binary/telemetry not present in this download; local prepared config matches observed case grid',
    new_gpu_runs=0,github_writes=0)
(out/'AUDIT.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print('Output:',out,'| checks:',audit['passed'],'/',audit['checks'],'| minimum timed sample (ms):',minimum)
