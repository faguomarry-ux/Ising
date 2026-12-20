"""Read-only checks of the archived observations used in appendices A–D."""
import csv
from collections import defaultdict
from math import isclose, isfinite, isnan, sqrt
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / 'benchmarks/three-questions'
EXT = ROOT / 'benchmarks/extended'
LONG = ROOT / 'report-data/long'
SEEDS = {'101', '1009', '2027', '4099'}


def read(path, count):
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count, (path, len(rows))
    return rows


def group(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields.split())].append(row)
    return dict(result)


def compare(row, key, expected):
    x = float(row[key])
    assert isclose(x, expected, abs_tol=1e-12, rel_tol=1e-10), (key, x, expected, row)


def vals(rows, field):
    return [float(r[field]) for r in rows]


def pairs(raw, summary, fields):
    observations, tables = group(raw, fields), group(summary, fields)
    assert observations.keys() == tables.keys()
    for key, rows in observations.items():
        entry, = tables[key]
        yield rows, entry


def sampling():
    base = MAIN / 'study'
    raw = read(base/'per-run.csv', 176)
    for r in raw:
        err = float(r['f'])-float(r['f_ref'])
        compare(r, 'abs_f_error', abs(err))
        compare(r, 'intrinsic', err-float(r['mc_residual']))
    for rows, r in pairs(raw, read(base/'aggregate.csv', 44), 'dim budget beta method'):
        assert {o['base_seed'] for o in rows} == SEEDS
        for field in ['tau','abs_f_error','free_energy_cost_s','intrinsic','mc_residual','accept']:
            if field == 'accept' and r['method'] == 'van':
                continue
            x = list(filter(isfinite, vals(rows, field)))
            if field == 'tau':
                assert len(x) == int(r['tau_n'])
            compare(r, field+'_mean', mean(x))
            if len(x)>1:
                compare(r, field+'_sd', stdev(x))
            else:
                assert field=='tau' and isnan(float(r['tau_sd']))
    print('A: 176 observations, 44 groups')


def architectures():
    curves = read(MAIN/'architecture/curves.csv', 21636)
    for rows, r in pairs(curves, read(MAIN/'architecture-summary.csv', 9), 'beta network'):
        runs = group(rows, 'seed')
        assert {s for s, in runs} == SEEDS
        for seq in runs.values():
            assert [int(x['step']) for x in seq] == list(range(601))
        end = [seq[-1] for seq in runs.values()]
        timed = [max((x for x in seq if float(x['train_s']) <= .1),
                     key=lambda x: int(x['step'])) for seq in runs.values()]
        for entries, src, dest in [(end,'train_s','seconds'),(end,'gap','gap'),(end,'tv','tv'),
                                   (timed,'gap','gap_at_100ms'),(timed,'step','steps_at_100ms')]:
            compare(r, dest, mean(vals(entries, src)))
        compare(r, 'gap_sd', stdev(vals(end,'gap')))
        compare(r, 'sd_at_100ms', stdev(vals(timed,'gap')))
    raw = read(EXT/'heldout.csv', 864)
    for rows, r in pairs(raw, read(EXT/'generalization-summary.csv',216), 'beta n network step'):
        assert {x['seed'] for x in rows} == SEEDS
        for field in ['train_nll','test_nll','population_nll','forward_kl_per_site','gap','tv']:
            compare(r, field, mean(vals(rows,field)))
            compare(r, field+'_sd', stdev(vals(rows,field)))
    for rows in group(raw, 'beta').values():
        entropy = [float(x['population_nll'])-float(x['forward_kl_per_site']) for x in rows]
        assert max(entropy)-min(entropy) < 1e-12
    subset = group([x for x in raw if x['beta']=='0.4' and x['n']=='64'], 'network step')
    for key, expected in [(('conv','50'), .58441), (('linear','50'), .60659), (('conv','600'), 1.43428)]:
        assert round(mean(vals(subset[key], 'test_nll')), 5) == expected
    for step, expected in [('50', .06458), ('600', 1.00232)]:
        assert round(mean(vals(subset['hidden',step], 'forward_kl_per_site')), 5) == expected
    matched = group([x for x in raw if x['step']=='600'], 'beta n seed')
    assert len(matched) == 36
    for rows in matched.values():
        assert min(rows,key=lambda x: float(x['test_nll']))['network']=='linear'
    print('B: 36 full-state runs, 108 fixed-data runs, 36 matched comparisons')


def denoising():
    fields = 'method mode steps'
    raw = read(MAIN/'paths/paths.csv',84)
    times = group(read(MAIN/'paths/timings.csv',240), fields)
    original = {}
    for rows, r in pairs(raw, read(MAIN/'denoise-summary.csv',66), fields+' predictor'):
        for f in ['tv','energy_error','abs_mag_error','train_s']:
            compare(r,f,mean(vals(rows,f)))
        if r['predictor']=='exact':
            key = tuple(r[k] for k in fields.split())
            original[key] = r
            assert len(times[key])==4
            compare(r,'median_ms',1000*median(vals(times[key],'seconds')))
        else:
            compare(r,'tv_sd',stdev(vals(rows,'tv')))
    keys = fields+' predictor'
    cost = group(read(EXT/'cost.csv',800),keys)
    summary = read(EXT/'edge-summary.csv',40)
    quality = read(EXT/'quality.csv',112)
    for method, expected in [('flow', (.00176, .00085)), ('diffusion', (.00180, .00087))]:
        runs = group([x for x in quality if x['method']==method and x['predictor']=='learned'
                      and x['steps']=='16'], 'seed')
        assert {seed for seed, in runs} == SEEDS
        differences = []
        for pair in runs.values():
            assert len(pair) == 2
            tv = {x['mode']: float(x['tv']) for x in pair}
            differences.append(tv['independent'] - tv['maxcov'])
        assert min(differences) > 0
        assert (round(mean(differences), 5), round(stdev(differences), 5)) == expected
    for rows, r in pairs(quality, summary, keys):
        key = tuple(r[k] for k in keys.split())
        assert {(x['seed'],int(x['repeat'])) for x in cost[key]} == {(s,j) for s in SEEDS for j in range(5)}
        compare(r,'ms',median(vals(cost[key],'ms')))
        for f in ['tv','energy_error','abs_mag_error','cov_mae']:
            compare(r,f,mean(vals(rows,f)))
            if r['predictor']!='exact':
                compare(r,f+'_sd',stdev(vals(rows,f)))
            elif f!='cov_mae':
                compare(r,f,float(original[key[:3]][f]))
    for method, rows in group(summary,'method').items():
        best = min((r for r in rows if float(r['ms'])<=17),key=lambda r:float(r['tv']))
        assert (best['predictor'],best['mode'],best['steps'])==('exact','independent','64')
        print('C:',method[0], '17 ms:', best['tv'], best['ms'])
    training = read(EXT/'training.csv',120)
    print('C: mean training seconds', mean(float(r['cumulative_s']) for r in training if r['step']=='3000'))


def papers():
    wu = read(LONG/'wu_summary.csv',40)
    for r in wu:
        compare(r,'relative_error',abs(float(r['f'])/float(r['exact'])-1))
    assert sum(float(r['relative_error']) < .001 for r in wu)==39
    chains = read(LONG/'chains.csv',276)
    for r in chains:
        compare(r,'tau6_seconds',float(r['tau6'])*float(r['seconds_per_sweep']))
    for rows,r in pairs(chains, read(LONG/'chen_summary.csv',23), 'layers beta'):
        assert sorted(int(x['disorder']) for x in rows)==list(range(17,29))
        for f in ['tau6','tau10','tau6_seconds','seconds_per_sweep']:
            x = mean(vals(rows,f))
            if isnan(x):
                assert f=='tau10' and isnan(float(r[f]))
            else:
                compare(r,f,x)
        compare(r,'tau6_sem',stdev(vals(rows,'tau6'))/sqrt(12))
    finite = [r for r in chains if isfinite(float(r['tau10']))]
    assert len(finite)==275 and sum(abs(float(r['tau10'])/float(r['tau6'])-1)>.2 for r in finite)==44
    for z,count,expected in [('0',60,[60,0]),('1',108,[107,106])]:
        matched = [{x['layers']:x for x in rows} for rows in group(chains,'beta disorder').values()]
        matched = [d for d in matched if z in d]
        assert len(matched)==count
        assert [sum(float(d['2'][f])<float(d[z][f]) for d in matched)
                for f in ['tau6','tau6_seconds']]==expected
    print('D: 40 evaluations, 276 chains, 23 groups')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    sampling()
    architectures()
    denoising()
    papers()
