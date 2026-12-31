"""Local, read-only projections of the fixed trial registry. Run from the Night02 root."""
from common import *
from collections import defaultdict,Counter
import csv,math
from proof import read,dump,sha
from pathlib import Path
def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def get_trials(finished=True):
    for root in ('public','study'):
        base=D/root
        for group in sorted(p for p in base.iterdir() if p.is_dir() and p.name!='learners'):
            f=group/'results.json'
            if finished and not f.exists():continue
            if f.exists():
                a=read(f)
                ids=[e['key']for e in a['records' if root=='public' else 'trials']]
                assert len(ids)==len(set(map(tuple,ids)))
                folders=[group/e[1]/(e[0]+f'{e[-2]:03d}_'+('L' if e[-1]>0 else 'R'))for e in ids]
            else:folders=[p.parent for p in sorted(group.glob('*/*/verified.json'))]
            for folder in folders:yield folder
def heading(array):return np.unwrap(np.arctan2(array[:,55],array[:,61]))
def trialrow(folder):
    g,k=folder.parent.parent.name,folder.parent.name
    m=read(folder/'score.json');v=read(folder/'verified.json')
    def first(tag):return next((q for q in m['measured']if q['tag']==tag),{})
    quality=m['quality'];h=first('race');q=quality.get('race',quality.get('cruise',{}))
    group='motor' if 'public' in folder.parts else 'memory'
    avg=lambda x:np.mean(x) if x is not None else None
    er=first('intermediate');em=first('secondRace')
    profile=dict(group=g,arm=k,uid=folder.name,index=int(folder.name[-5:-2]),side=folder.name[-1],source=folder.relative_to(D).as_posix(),seconds=m['duration'],n=m['n'],completed=m['safety']['full'],stop=m['stopped'],turn=m['turnOK'],safeEnd=m['safety']['full'] and m['stopped'] and m['turnOK'],
        strictOld=m['strict'],passR2=m['mixed'],fromReset=m['fromReset'],racePass=m['runOK'],both200=bool(m['mixed'] and (h.get('actual') or 0)>=2.),faults='|'.join(m['mixedFailures']),steps=m['nSteps'],
        cruise=first('cruise').get('actual'),race=h.get('actual') if h.get('completed') else None,want=h.get('want'),raceSeconds=h.get('sec'),alternating=h.get('alternating'),airMs=h.get('flightMs'),raceSlip=h.get('peakAll'),raceClear=h.get('clearance'),raceLift=h.get('lift'),cadence=h.get('cadence'),
        second=em.get('actual'),secondAlternating=em.get('alternating'),middle=er.get('actual'),middleIntent=er.get('want'),middleSlip=er.get('peakAll'),
        knee=avg(q.get('knee')),hip=avg(q.get('hip')),ankle=avg(q.get('ankle')),elbow=avg(q.get('elbow')),shoulder=avg(q.get('shoulder')),armRange=avg(q.get('armM')),armFoot=q.get('corr'),impact=q.get('peakBW'),loading=q.get('maxLoadingBwSec'),penetration=q.get('penMM'),comVertical=q.get('comZmm'),comVRms=q.get('comVrms'),wattAbs=q.get('powerAbsW'),
        slip=m['slipAll'],clearMm=(m.get('minClear')or 0)*1e3,liftMm=(m.get('minLift')or 0)*1e3,contactMM=m['rollPeakMM'],gapMM=m['expandedGap']['minMm'],gap0=m['expandedGap']['sinceResetMm'],initial=m['initialGap'],peakBW=m['peakLoad']/441.405855,penMM=m['maxPen']*1000,stopLag=m.get('stopDelay'),stoppingSpeed=m.get('stopSpeed2s'),vRMSE=m.get('vRMSE'),yawRMSE=m.get('yawRMSE'),turns='|'.join('%.2f'%y for y in m['turns']),
        nnUs=m['actionUs']['mean']/4,rawSHA=v['files']['real.npz'],proof=sha(folder/'verified.json'),weight=v.get('weights',v.get('weight')),actSeconds=v.get('actionPhysicsSec'),decSeconds=v.get('decisionSeconds'),saveSeconds=v.get('saveSec'),auditSeconds=v.get('independentPhysicsAndScoringSec'),repeatSeconds=v.get('policyRecheckAndHashSec'))
    if 'footwork' in m:
        info=m['footwork'];profile.update(marks=info['n'],err=info['mean'],worst=info['max'],hits=info['hits'],app=info['pass5'],loaded=info['loaded'])
    if 'perturbation' in m:
        b=m['perturbation'];profile.update(late=b['lateOK'],recovered=b['resumed'],force=b['peakN'],pulse=b['impulseNs'][0],delay=b['firstRecoveredMs'],lateSlip=b['lateSlip'],lateV=b['lateV'],postEnd=b['settledComplete'],fullGap=b['allGeometry'])
    return profile
def summary(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['group'],r['arm']].append(r)
    tab=[]
    for (g,k),items in sorted(grouped.items()):
        def collect(name):return [a[name]for a in items if a.get(name)!=None]
        z=dict(group=g,arm=k,n=len(items),steps=sum(collect('n')))
        for key in ('completed','stop','turn','safeEnd','strictOld','passR2','fromReset','racePass','both200','app','hits','marks','loaded','postEnd','recovered','late','fullGap'):
            a=collect(key)
            if a:z[key]=int(sum(a))
        for key in ('cruise','race','want','raceSeconds','alternating','airMs','raceSlip','raceClear','raceLift','cadence','middle','second','knee','hip','ankle','elbow','shoulder','armRange','armFoot','impact','loading','penetration','comVertical','comVRms','wattAbs','slip','clearMm','liftMm','contactMM','gapMM','gap0','peakBW','penMM','stopLag','vRMSE','yawRMSE','nnUs','err','worst','delay','lateSlip','lateV','force'):
            a=collect(key)
            if a:z[key]=float(np.mean(a));z[key+'Min']=float(min(a));z[key+'Max']=float(max(a))
        z['reasons']=dict(Counter(k for r in items for k in r['faults'].split('|') if k))
        tab.append(z)
    return tab
if __name__=='__main__':
    out=[trialrow(d)for d in get_trials('--live' not in sys.argv)]
    s=summary(out)
    for r in s:print(r['group'],r['arm'],r['n'],r['passR2'],r.get('racePass'),r.get('app'),r.get('recovered'),round(r.get('race',-1),4),r['reasons'])
    if '--write' in sys.argv:
        dump('evidence/summary.json',s);write_csv('evidence/trials.csv',out);write_csv('evidence/summary.csv',s)


