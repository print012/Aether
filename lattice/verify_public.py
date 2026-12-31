"""Public lattice snapshot. Python 3.9+, stdlib only, no policy execution."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, json, math

ROOT = Path(__file__).resolve().parent

def check(cond, reason):
    if not cond:
        raise ValueError(reason)

def read(path):
    return json.loads((ROOT / path).read_bytes())

def rows(name):
    with (ROOT / 'evidence' / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def digest(p):
    if p.suffix in {'.jpg','.mp4'}:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def paired(items, by, method, identities, cases, common):
    groups = defaultdict(list)
    for r in items:
        groups[tuple(r[k] for k in by.split())].append(r)
        check(r['passed'] in ('True','False'), 'non-boolean result')
        check((r['passed']=='True') == (not r['why']), 'failure labels')
    check(len(groups)==cases, (method,len(groups)))
    for case, records in groups.items():
        check(sorted(r[method] for r in records)==sorted(identities.split()), case)
        for k in common.split():
            check(len(set(r[k] for r in records))==1 and records[0][k], (case,k))

def passes(items, key):
    return Counter(r[key] for r in items if r['passed']=='True')

def main():
    files = read('SHA256.json')
    for f,d in files.items():
        p = (ROOT/f).resolve()
        check(ROOT in p.parents and digest(p)==d, f)
    motor,stress,recall,confirm,bridge = [rows(n+'_trials') for n in ('motor','stress','recall','confirm','bridge')]
    paired(motor,'group arm index side','model','L3 L34',704,'state request goalSteps weight')
    check(all(r['weight']==read('evidence/identities.json')['weights']['Lattice'] for r in motor),'Lattice')
    fresh = [r for r in motor if r['group'] in ('ReflexBlind','ReflexRepeat')]
    for name,a,b in [('Main',61,64),('Dash',61,64),('Lane',44,53),('Hard',36,44),('Tempo',36,63),('Walk',51,61),('Surge',61,64)]:
        tab = [r for r in fresh if r['arm']==name]
        check(len(tab)==128 and passes(tab,'model')=={'L3':a,'L34':b},name)
        for r in tab:
            if r['passed']=='True':
                check(r['completed']==r['stopped']==r['fromReset']=='True' and float(r['slip'])<.25 and min(float(r[k]) for k in ['clearanceMM','liftMM'])>=30 and float(r['gapMM'])>=0,name)
                if name!='Walk':
                    check(float(r['race'])>=1.8 and int(r['alternating'])>=8,name)
    check(passes(fresh,'model')=={'L3':350,'L34':413},'fresh')
    check(passes([r for r in motor if r not in fresh],'model')=={'L3':186,'L34':230},'regression')
    paired(stress,'direction meanN index side','model','L3 L34 NoSense',160,'state request schedule')
    for axis,n,expected in [('side',15,[1,0,32]),('side',28,[0,0,14]),('side',50,[0,0,0]),('fore',15,[12,13,12]),('oblique',20,[0,0,13])]:
        part=[r for r in stress if r['direction']==axis and int(r['meanN'])==n]
        count=passes(part,'model')
        check(len(part)==96 and [count[k] for k in ['L3','NoSense','L34']]==expected,(axis,n))
    paired(recall,'uid','agent','Geometry Damped Wrong Few Split Joint Quiet',96,'q0 prefix plan goal')
    paired(confirm,'uid','agent','Split JointTuned Wrong Few Joint',96,'q0 prefix plan goal')
    paired(bridge,'index first strength','treatment','Base Memory Reflex Off Scramble Together',64,'q0 opening prefixCommand prefixTicks impulseSHA forceThroughTargets goal plan')
    for tab in (recall,confirm,bridge):
        for r in tab:
            check((r['passed']=='True')==(r['motion']=='True' and r['hits']==r['targets']),r['uid'])
    check(passes(recall,'agent')==Counter(Split=74,Few=61,Joint=41),'primary memory')
    check(passes(confirm,'agent')==Counter(Split=83,Few=44,Joint=28,JointTuned=62),'confirmation')
    land=defaultdict(list)
    for r in rows('landings'):
        err=1000*math.hypot(*(float(r['actual'+k])-float(r['target'+k]) for k in 'XZ'))
        check(abs(err-float(r['errorMM']))<1e-8,'position')
        ok=err<=5 and r['loaded']=='True' and float(r['force'])>=30
        check(ok==(r['hit']=='True'),'hit')
        land[r['uid'],r['agent']].append(ok)
    for r in recall:
        z=land[r['uid'],r['agent']]
        check(len(z)==int(r['targets']) and sum(z)==int(r['hits']),r['uid'])
    check(sum(int(r['hits']) for r in recall if r['agent']=='Split')==3060,'total hits')
    for level,n in [('15',29),('28',14)]:
        check(passes([r for r in bridge if r['strength']==level],'treatment')=={'Together':n},level)
    trials=motor+stress+recall+confirm+bridge
    check(len(trials)==3424 and len(rows('ablation'))==608,'denominator')
    check(sum(int(r.get('steps',r.get('stepCount'))) for r in trials)==72028181,'steps')
    known={r['raw'] for r in trials}
    for p in (ROOT/'media').glob('*.mp4'):
        m=read(p.with_suffix('.json'))
        check(digest(p)==m['sha'] and p.stat().st_size==m['bytes'],p)
        if 'sources' in m:
            check(set(m['sources'])<=known,p)
    print('OK | 3424 trials + 608 diagnostics | L3 350/448 | L3+L4 413/448')
    print('L5 Split 74/96 | independent 83/96 vs 62/96 | two pushes 29/32 and 14/32')
    print('Public records and hashes only. No inference or physics replay.')

if __name__=='__main__':
    main()
