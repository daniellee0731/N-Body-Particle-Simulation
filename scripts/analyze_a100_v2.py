"""CPU-only analysis of downloaded v2 confirmation CSVs; no CUDA execution."""
from pathlib import Path
import argparse, csv, json, sys, hashlib, statistics, collections, math, re, html, shutil
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Analyze the completed 5790-sample A100 v2 dataset; no CUDA calls.')
parser.add_argument('--input',type=Path,default=ROOT/'experiments/results/gpu/a100_v2_20261124/raw')
parser.add_argument('--output',type=Path,default=ROOT/'build/gpu-analysis')
parser.add_argument('--config',type=Path,default=ROOT/'experiments/results/gpu/a100_v2_20261124/provenance/MEASUREMENT_PREPARED_CONFIG.json')
args=parser.parse_args()
source=args.input.resolve();out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True);figs=out/'figures';figs.mkdir(exist_ok=True);tables=out/'tables';tables.mkdir(exist_ok=True)
def read(name):
    with (source/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (tables/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def med(x):return float(statistics.median(x))
def near(a,b):return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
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

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white'})
colors=['#2563eb','#059669','#e87916','#be123c','#7c3aed'];captions=[]
def savefig(fig,name,title,caption):
    fig.savefig(figs/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(figs/(name+'.svg'),bbox_inches='tight');plt.close(fig);captions.append((name,title,caption));print('FIGURE',name,flush=True)
def nx(ax,n):
    ticks=[8192,32768,65536,131072,262144,1048576] if len(n)>6 else n
    ax.set_xscale('log',base=2);ax.set_xticks(ticks,['1M' if x==1048576 else f'{x//1024}K' for x in ticks],rotation=30,ha='right');ax.set_xlabel('Particles N (K=1024)')

fig,axs=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
for c,color in zip(['orig-naive:256:0','orig-tiled:256:0','packed-naive:256:0','packed-tiled:256:0','fused:256:0'],colors):
    vals=[timing('plummer',n,c) for n in ns['plummer']];axs[0].plot(ns['plummer'],vals,'.-',label=c.split(':')[0],c=color)
    mids=[];los=[];his=[]
    for n in ns['plummer']:
        m,lo,hi=comparison('plummer',n,'orig-naive:256:0',c);mids.append(m);los.append(lo);his.append(hi)
    axs[1].plot(ns['plummer'],mids,'.-',label=c.split(':')[0],c=color);axs[1].fill_between(ns['plummer'],los,his,color=color,alpha=.15)
for ax in axs:nx(ax,ns['plummer']);ax.legend(fontsize=8)
axs[0].set_yscale('log');axs[0].set_ylabel('Median of session medians (ms / physics step)');axs[0].set_title('Plummer: common B256');axs[1].axhline(1,c='black',ls='--');axs[1].set_ylabel('Paired speedup vs original naive B256');axs[1].set_title('Line: median of 3 session ratios; band: min to max')
savefig(fig,'01_exact_B256','固定 block 的 exact 比較','所有方法固定 B256，較能避免 block 差異混入。時間越低越好；加速比 >1 才較快。陰影是三次 session 的範圍，不是跨 session 的 95% 信賴區間。')

fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for ax,name,color in zip(axs.flat,[r['strategy'] for r in abl[:5]],colors):
    q=[r for r in abl if r['scenario']=='plummer' and r['strategy']==name];n=[r['particles'] for r in q];ax.plot(n,[r['speedup'] for r in q],'.-',c=color);ax.fill_between(n,[r['min_session_speedup'] for r in q],[r['max_session_speedup'] for r in q],color=color,alpha=.2);nx(ax,n);ax.axhline(1,c='black',ls='--');ax.set_title(name);ax.set_ylabel('Paired baseline / candidate (>1 is faster)')
axs[1,2].axis('off');axs[1,2].text(.02,.92,'All comparisons use B256.\n\nPacked design changes both layout\nand restrict annotations.\n\nBranch removal can change generated\ninstructions; it is not guaranteed faster.\n\nBands show the 3-session range.',va='top',fontsize=11)
savefig(fig,'02_strategy_ablation','單項與疊加策略怎麼比較','Original tiling：orig-naive→orig-tiled；packed：orig-naive→packed-naive；packed 後 tiling：packed-naive→packed-tiled；branch removal：packed-naive→branchless；fusion：branchless→fused。Packed 是資料布局與 restrict 的組合，仍不能拆成各自的因果收益。')

fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
for ax,s in zip(axs,scenes):
    n=ns[s]
    for t,c in zip(thetas,colors):
        q=[r for r in bh if r['scenario']==s and r['theta']==t];ax.plot(n,[r['median_paired_speedup'] for r in q],'.-',c=c,label=f'theta={t:g}');ax.fill_between(n,[r['min_session_speedup'] for r in q],[r['max_session_speedup'] for r in q],color=c,alpha=.2)
    nx(ax,n);ax.set_yscale('log');ax.axhline(1,c='black',ls='--');ax.set_title(s.capitalize());ax.set_ylabel('Predeclared direct / BH paired speedup');ax.legend(fontsize=8)
fig.suptitle('BH includes tree rebuild + force + integration; same scene/N/round/allocation',fontsize=13)
savefig(fig,'03_bh_speedup','BH 配對加速與交叉點','Plummer 的 direct 基準事先從舊 A100 production 候選結果指定；disk/collapse 固定 fused B256，不稱為所有 direct 方法中的最佳。每組配對在同一 session/round，三次結果分開計算。')

fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained');n=ns['plummer'][2:6]
for i in sessions:
    y=[med(ratios(i,unit('plummer',x),primary('plummer',x),'bh:256:0.5')) for x in n];axs[0].plot(n,y,'o-',label='session '+str(i),c=colors[i])
axs[0].axhline(1,c='black',ls='--');axs[0].set_xticks(n,[f'{x:,}' for x in n],rotation=25);axs[0].set_xlabel('Particles N');axs[0].set_ylabel('Predeclared direct / BH theta=0.5');axs[0].set_title('Discrete crossover region: Plummer');axs[0].legend(fontsize=8)
for c,col in [('packed-tiled:256:0','#059669'),('bh:256:0.5','#2563eb')]:axs[1].plot(n,[timing('plummer',x,c) for x in n],'o-',label=c,c=col)
axs[1].set_xticks(n,[f'{x:,}' for x in n],rotation=25);axs[1].set_xlabel('Particles N');axs[1].set_ylabel('Median of session medians (ms / step)');axs[1].set_title('Common direct B256 reference for timing context');axs[1].legend(fontsize=8)
savefig(fig,'04_crossover_detail','交叉點附近的細看','θ=.5 在 49,152 對預先基準仍較慢，在 57,344 三次都較快。這是離散觀察，不能聲稱精確或唯一的門檻；曲線也不完全單調。右圖固定 packed-tiled B256，和左圖的預先指定 block 基準不同，刻意標明以免混淆。')

fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for col,s in enumerate(scenes):
    for row,key in enumerate(['nrms_force_error','p95_relative_error']):
        ax=axs[row,col]
        for t,c in zip(thetas,colors):ax.plot(ns[s],[100*float(error(s,n,t)[key]) for n in ns[s]],'o-',label=f'theta={t:g}',c=c)
        nx(ax,ns[s]);ax.set_yscale('log');ax.axhline(1,c='gray',ls='--');ax.set_title(s.capitalize());ax.set_ylabel('Force NRMS (%)' if row==0 else 'p95 relative force error (%)')
        if row==0:ax.legend(fontsize=8)
savefig(fig,'05_bh_accuracy','BH 初始力誤差','抽出 256 個 targets，每個都對全部 N 個來源做 CPU FP64 reference。NRMS 是向量整體 RMS 誤差比例；p95 是粒子個別相對誤差的第95百分位。不是每一顆粒子的上限，也不是長期 trajectory 誤差。')

fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
for ax,s in zip(axs,scenes):
    q=[r for r in bh if r['scenario']==s and r['particles']==1048576]
    for r,c in zip(q,colors):ax.scatter(r['nrms_pct'],r['median_paired_speedup'],s=90,c=c);ax.annotate(f"theta={r['theta']:g}\n{r['median_paired_speedup']:.2f}x",(r['nrms_pct'],r['median_paired_speedup']),xytext=(6,7),textcoords='offset points',fontsize=9)
    ax.set_xscale('log');ax.set_xlim(.1,5);ax.set_xticks([.1,.3,1,3],['0.1','0.3','1','3']);ax.xaxis.set_minor_formatter(NullFormatter());ax.set_ylim(0,max(r['median_paired_speedup'] for r in q)*1.35);ax.set_xlabel('Initial force NRMS (%)');ax.set_ylabel('Paired speedup vs predeclared direct');ax.set_title(s.capitalize()+', N=1,048,576')
savefig(fig,'06_bh_speed_accuracy','一百萬粒子的速度與精度取捨','向左誤差更小，向上更快。同一 θ 在不同場景的時間與誤差差很多；不能以 Plummer 的 0.32% 誤差保證 disk 同樣精確。圖中用的是每場景各自的預先 direct 基準。')

hardware=table(['Session','Host','GPU UUID（縮寫）'],[[r['session'],r['host'],r['gpu_uuid'][:20]+'…'] for r in environment])
counts_table=table(['場景','粒子數 N','組數'],[[s,', '.join(f'{n:,}' for n in ns[s]),len(ns[s])] for s in scenes])
et=table(['Plummer N','調過 block 的 naive','最快觀察 exact','時間 ms/步','對調過 block naive 的加速'],[[f"{r['particles']:,}",r['tuned_naive'],r['observed_fastest_case'],f"{r['observed_fastest_ms']:,.3f}",f"{r['median_session_paired_speedup']:.3f}x"] for r in exact if r['scenario']=='plummer'])
bt=table(['場景','θ','時間 ms/步','預先 direct','paired 加速','三次範圍','初始 NRMS','p95'],[[r['scenario'],r['theta'],f"{r['BH_ms']:,.3f}",r['primary_direct_case'],f"{r['median_paired_speedup']:.2f}x",f"{r['min_session_speedup']:.2f}–{r['max_session_speedup']:.2f}x",f"{r['nrms_pct']:.3f}%",f"{r['p95_pct']:.3f}%"] for r in bh if r['particles']==1048576])
ct=table(['場景','θ','前一個 N','三次都較快的首個已測 N'],[[r['scenario'],r['theta'],r['previous_tested_N'] or '無更小已測點',r['first_tested_N_faster_in_all_sessions'] or '未觀察到'] for r in cross])
minimum=min(float(r['timed_wall_ms']) for r in raw)
first57=next(r for r in bh if r['scenario']=='plummer' and r['particles']==57344 and r['theta']==.5)
report=f'''# A100 v2 複測結果與粒子清單

分析日期：2026-11-28（此資料集）。來源：`{source}`。本次只分析既有 CSV，沒有跑 GPU、沒有上傳 GitHub，也沒有改原始下載檔。

## 先回答：GPU 跑過哪些粒子數？

這份 v2：共 9 種不同 N、17 組 scene/N，每組跑三個 allocations、各設定10輪，共5,790筆 timing；另有51組初始BH誤差。

{counts_table}

先前第一輪大 sweep：21種 N，從1,024到1,048,576；清單為 1,024、1,536、2,048、3,072、4,096、6,144、8,192、12,288、16,384、24,576、32,768、49,152、65,536、98,304、131,072、196,608、262,144、393,216、524,288、786,432、1,048,576。v2 新加57,344、73,728細看交叉點。兩份資料不合併成同一統計母體。

## 量了哪些版本？

每組固定B256量 original naive/tiled、packed naive/tiled、branchless、fused，BH θ=.375/.5/.75。
Plummer 另有事先選定的 block 候選。Register blocking、shuffle、SoA 是上次探索的版本，本次沒有重新測。

## 完整性與硬體

51/51工作完成，5790筆timing、579組session-setting medians、51筆accuracy。實際最短timed sample={minimum:.6f}ms，全部達1000ms。
已重新核對raw平均分母、fixed K=4、各設定10輪、所有原始中位數、1392筆paired中位數與464筆跨session摘要。檢查數見AUDIT.json。

{hardware}

**三次allocation實際用了{len(uuids)}張A100**：session0/1同一張，session2另一張；全為A100-PCIE-40GB、driver570.195.03。不能寫成三張不同GPU或30次獨立硬體實驗。跨session圖帶是min/max，不是95%CI。
目前下載只有analysis資料，沒有遠端凍結source/config、build_status、binary或telemetry；因此這次能重算CSV統計與核對準備設定，不能獨立重驗遠端binary/source hash或判斷clock/power變化。

## Exact：結論大致重現，最佳版本隨N改變

{et}

時間是先每個session取10輪median，再取3個session median的median。加速比是每輪baseline/candidate，再每session取median，最後取3個session的median；兩者不一定剛好等於表上兩個時間相除。
上述最快版本是看完新資料後的描述性勝者，不是獨立預先選定的單一勝者。公平基準用同樣調block的naive。固定B256的比較在圖01；逐策略的匹配比較在圖02。
原始tiling在小N有益，在1M反而較慢。Packed設計與packed-tiled較穩定；移除self branch不保證更快；fusion要和相同block的branchless比較，不能把整組packed+branchless+fusion的收益都說成fusion單項功勞。所有exact仍是O(N²)。

## BH：大N有效，必須同時交代誤差

一百萬粒子：

{bt}

這次BH/direct在同一scene/N/round/allocation，比上次跨unit的描述性ratio更公平。Plummer參考事先指定的舊production候選；disk/collapse參考事先指定fused B256，不聲稱它是所有可能direct的最佳。所有BH都B256，包含每步重建樹。
Disk在1M、θ=.5的NRMS約1.05%，不能沿用Plummer約.32%的精度宣稱。選θ時先定義NRMS/p95需求；θ不是全場景通用的誤差保證。

## 交叉點是否更清楚？

{ct}

Plummer θ=.5：49,152對預先基準仍慢；新增57,344在三次都快，median加速{first57['median_paired_speedup']:.3f}x，session範圍{first57['min_session_speedup']:.3f}–{first57['max_session_speedup']:.3f}x。這比上次只看到65,536略快更有資訊。
仍只能說測到的由慢轉快區間是49,152→57,344，不能聲稱有精確且唯一的門檻。曲線不完全單調、block基準也會隨N變動；圖04分別標出預先基準與固定B256的比較。

## 計時和誤差到底代表什麼？

每batch reset同一初始狀態，2步不計時、固定4步計時；實際timed spans至少累積1秒。Wall包含CPU派送、events、同步physics；BH含build/force/integration。不含allocation、upload/reset、warmup、readback、recording、rendering，不能當作FPS或完整應用的端到端加速。
Fused force_ms包含integration；integration_ms只是殘餘event span。此版本沒有新的profiling；不要把舊NCU counter當成這次又重測過。
BH誤差在initial snapshot抽256個targets，各自對N個sources做獨立CPU FP64。NRMS=sqrt(sum|error|²/sum|reference|²)，乘100為百分比；p95為抽樣個別相對誤差的第95百分位。不是所有粒子的上限，也不是第3–6步或長軌跡的同步誤差保證。沒有新的長期energy/angular-momentum檢查。
資料沒有CPU performance baseline，這些speedup不能說成GPU對CPU。也不能直接將舊3050Ti資料除以這次A100時間來證明硬體加速。

## 建議報告怎麼講

“The integrated CUDA implementation completed three allocations on two physical A100 GPUs. We measured 17 scene–particle-count combinations and collected 5,790 timing samples. Every sample accumulated at least one second of actual timed physics updates. Exact optimizations provided size-dependent gains. Barnes–Hut provided larger gains at large N, with scene-dependent approximation error. Matched comparisons and the added counts near the crossover confirmed that no optimization is universally best.”

## 檔案

START_HERE.html可用瀏覽器直接開；figures含6張PNG與SVG；tables含hardware、exact、BH、策略比較與交叉點。AUDIT.json記下輸入hash、檢查結果與分析限制。analyze_a100_v2.py為重現程式（Python/NumPy/Matplotlib；不呼叫CUDA）。原始CSV留在Downloads/analysis。

## 逐張圖

'''
for name,title,cap in captions:report+=f'### {title}\n\n![{title}](figures/{name}.png)\n\n{cap}\n\n'
(out/'REPORT_zh.md').write_text(report,encoding='utf-8-sig')
def inline(t):
    t=html.escape(t);t=re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',t);return re.sub(r'`([^`]+)`',r'<code>\1</code>',t)
lines=report.splitlines();parts=[];i=0
while i<len(lines):
    line=lines[i]
    if not line:i+=1;continue
    if line.startswith('|'):
        block=[]
        while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
        parts.append('<div class="scroll"><table><tr>'+''.join('<th>'+inline(c)+'</th>' for c in block[0].strip('|').split('|'))+'</tr>')
        for row in block[2:]:parts.append('<tr>'+''.join('<td>'+inline(c)+'</td>' for c in row.strip('|').split('|'))+'</tr>')
        parts.append('</table></div>');continue
    m=re.match(r'!\[([^]]*)\]\(([^)]+)\)',line)
    if m:parts.append('<img src="'+m[2]+'" alt="'+m[1]+'">')
    elif line.startswith('#'):
        level=len(line)-len(line.lstrip('#'));parts.append(f'<h{level}>'+inline(line[level:].strip())+f'</h{level}>')
    else:parts.append('<p>'+inline(line)+'</p>')
    i+=1
page='''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A100 v2 results</title><style>body{font:17px/1.8 "Microsoft JhengHei",system-ui,sans-serif;background:#f1f5f9;color:#172033;margin:0}main{max-width:1200px;margin:auto;background:white;padding:30px 5vw 80px}h1,h2,h3{color:#163a63}h2{margin-top:42px;border-top:2px solid #dbeafe;padding-top:18px}img{width:100%;height:auto;margin:16px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th{background:#163a63;color:white}td,th{padding:9px 10px;border-bottom:1px solid #dbe4ef;text-align:left}tr:nth-child(even){background:#f1f5f9}code{font:14px Consolas,monospace;background:#eef2f6;overflow-wrap:anywhere}strong{color:#163a63}</style><main>'''+''.join(parts)+'</main></html>'
(out/'START_HERE.html').write_text(page,encoding='utf-8')
audit=dict(created_utc=datetime.now(timezone.utc).isoformat(),input_directory=str(source),input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
    checks=len(checks),passed=sum(x['passed'] for x in checks),failures=[x for x in checks if not x['passed']],
    unique_gpu_uuids=len(uuids),timed_sample_min_ms=minimum,particles_by_scenario=ns,
    analysis_scope='CSV statistics independently checked; frozen remote source/config/binary/telemetry not present in this download; local prepared config matches observed case grid',
    new_gpu_runs=0,github_writes=0)
(out/'AUDIT.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
if Path(__file__).resolve() != (out/'analyze_a100_v2.py').resolve(): shutil.copy2(__file__,out/'analyze_a100_v2.py')
print('OUTPUT',out,'AUDIT',audit['passed'],'/',audit['checks'],flush=True)
print('EXACT',json.dumps([r for r in exact if r['scenario']=='plummer']),flush=True)
print('BH_1M',json.dumps([r for r in bh if r['particles']==1048576]),flush=True)
