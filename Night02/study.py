"""A frozen public self-practice study, including the acquisition cost of every prefix.
Training origin and sample count are fixed; no test record is used to choose a learner."""
import proof
from proof import D,read,inline_npz,ahash,dump,sha
from memoryfit import *
from pathlib import Path
from functools import lru_cache
STUDY=D/'study'
ARMS=dict(Growth=['Dead','Geometry','Damped','Local','Scramble','One','Four','Full'],
          Spots=['Damped','Scramble','Full'],Transfer=['Damped','Source','D1','A1','Bad1','D12'])
def practice_ids():return [*range(16,48),*range(60,92)]
def names(group):
    return [(group,k,i,side)for i in range(len(groups[group]))for side in (1,-1)for k in ARMS[group]]
def locate(key):
    group,k,i,side=key
    return STUDY/group/k/(group+f'{i:03d}_'+('L'if side>0 else 'R'))
def acquisition(i):return 'Memory',('After' if i>=60 else 'Before'),i,1-2*(i%2)
@lru_cache(maxsize=1)
def system(wp,actor):
    return Feet(wp,actor,jobs=1)
def donors(group,k,i):
    if k in ['Damped','Dead','Geometry']:return []
    if group!='Transfer':
        length={'One':1,'Four':4}.get(k,32)
        return list(range(16,16+length))
    if k=='Source':return list(range(16,48))
    if k=='D1':return [60+i]
    if k in ['A1','Bad1']:return [*range(16,48),60+i]
    if k=='D12':return [60+(i+j)%32 for j in range(12)]
    raise KeyError(k)
def fitkey(group,k,i):
    return (k+f'{i:03d}') if k in ('Bad1','A1','D1','D12') else k
def train(indices,records,k):
    if len(indices)==0:return armfit(None,None,k)
    def stack(ids):
        return tuple(np.vstack([records[j][p] for j in ids]) for p in range(2))
    if k in ['Bad1','A1']:
        X,U=stack(indices[:-1])
        prior=armfit(X,U,'Scramble' if k=='Bad1' else 'Full')[0]
        x,u=stack(indices[-1:])
        z=(feature(x,2)-prior['m'])/prior['sd'];z=np.c_[z,np.ones(len(z))]
        residual=u-predict(x,prior)
        b=np.linalg.solve(z.T@z+.038*len(z)*np.eye(z.shape[1]),z.T@residual)
        prior['W']=prior['W']+b[:-1];prior['b']=prior['b']+b[-1]
        return prior,{}
    X,U=stack(indices)
    return armfit(X,U,'Full' if k in ('D1','D12','Source') else k)
def learner_storage(records,save=True):
    target=STUDY/'learners'
    if save:target.mkdir(exist_ok=False)
    fits={}
    for group in ARMS:
        for _,k,i,side in names(group):
            code=fitkey(group,k,i)
            if code in fits:continue
            ids=donors(group,k,i)
            tt=time.perf_counter();f,cfg=train(ids,records,k)
            dt=time.perf_counter()-tt
            fn=target/(code+'.npz');fp=None
            if f is not None:
                if save:np.savez(fn,**f)
                else:
                    actual=inline_npz(fn)
                    for a,v in f.items():assert np.array_equal(v,actual[a]),(code,a)
                fp=sha(fn)
            fits[code]=dict(indices=ids,fitSec=dt,sha=fp,options=cfg,observations=sum(len(records[j][0]) for j in ids))
    return fits
def loadstored():
    return {i:make_xy(inline_npz(locate(acquisition(i))/'decisions.npz'))for i in practice_ids()}
def practice_plan(wp,actor):
    STUDY.mkdir(exist_ok=False)
    pins=proof.pinned([wp,actor+'.c','pulse'+actor+'.c','feet.py','pulse_step.c','stones.py','markcheck.py','study.py','proof.py','memoryfit.py','docs/GROWTH_PLAN.md','docs/TRANSFER_PLAN.md','docs/newseeds.json','docs/public_reset_sha.json','docs/clean.json'])
    dump(STUDY/'plan.json',dict(start=time.time(),wp=wp,actor=actor,train=practice_ids(),arms=ARMS,counts={k:len(names(k)) for k in ARMS},pins=pins,marks=16,radiusMM=5.0))
def fitall():
    plan=read(STUDY/'plan.json');proof.confirm(plan['pins'])
    cost={};records={}
    for i in plan['train']:
        loc=locate(acquisition(i));meta=read(loc/'verified.json')
        assert meta['files']['decisions.npz']==sha(loc/'decisions.npz')
        rec=inline_npz(loc/'decisions.npz')
        X,U=make_xy(rec)
        if rec['failed']:X=X[:-1];U=U[:-1]
        records[i]=X,U
        cost[i]=dict(steps=meta['steps'],samples=len(X),early=bool(rec['failed']),measured=meta['mixed'],seconds=meta['decisionSeconds'],trial=sha(loc/'verified.json'))
    fits=learner_storage(records)
    for k,v in fits.items():
        v.update(chargedSteps=sum(cost[i]['steps'] for i in v['indices']),chargedSeconds=sum(cost[i]['seconds'] for i in v['indices']))
    dump(STUDY/'frozen.json',dict(time=time.time(),cost=cost,fits=fits,totalSimulatorSteps=sum(c['steps']for c in cost.values()),plan=sha(STUDY/'plan.json')))
def getlearner(group,k,i):
    code=fitkey(group,k,i);v=read(STUDY/'frozen.json')['fits'][code]
    assert donors(group,k,i)==v['indices']
    if not v['sha']:return None,v['options']
    path=STUDY/'learners'/(code+'.npz')
    assert sha(path)==v['sha']
    return inline_npz(path),v['options']
def generate(key,wp,actor):
    group,k,i,side=key
    A=system(wp,actor);test=group!='Memory'
    if not test:r=A.trial(group,i,side,practice(i,28),num=28,transfer=i>=60)
    else:
        f,cfg=getlearner(group,k,i)
        course=task(i,group,16)
        r=A.trial(group,i,side,agent(course,f,**cfg),num=16,formal=True,transfer=group=='Transfer')
        r['course']=course
    r['test']=test
    return r,combine_spec(r)
def worker(arg):
    key,action,wp,actor=arg
    loc=locate(key)
    if action=='run' and (loc/'verified.json').exists():
        return proof.verify(loc,wp,actor,None,None,filesOnly=True)
    if action=='hash':return proof.verify(loc,wp,actor,None,None,filesOnly=True)
    r,s=generate(key,wp,actor)
    if action=='run':return proof.run(loc,wp,actor,s,r['cmd'],r)
    if action=='verify':return proof.verify(loc,wp,actor,s,r['cmd'],r)
    raise KeyError(action)
def execute_study(action,group,jobs=8,subset=None):
    plan=read(STUDY/'plan.json');proof.confirm(plan['pins'])
    if group=='Memory':
        keys=[acquisition(i) for i in plan['train']]
    else:
        assert read(STUDY/'frozen.json')['plan']==sha(STUDY/'plan.json')
        keys=names(group)
    if subset is not None:keys=[k for k in keys if k[2] in subset]
    start=time.time()
    rows=proof.launch([(key,action,plan['wp'],plan['actor']) for key in keys],worker,jobs)
    if action=='run':
        dump(STUDY/group/'results.json',dict(group=group,start=start,end=time.time(),trials=[dict(key=k,sha=sha(locate(k)/'verified.json'))for k in keys],steps=sum(r['steps']for r in rows)))
    return rows
def verify_learners():
    records={}
    for i in practice_ids():
        rec=inline_npz(locate(acquisition(i))/'decisions.npz')
        x,y=make_xy(rec)
        if rec['failed']:x=x[:-1];y=y[:-1]
        records[i]=x,y
    fits=learner_storage(records,False);saved=read(STUDY/'frozen.json')['fits']
    for k,r in fits.items():
        for fld in ('indices','options','observations','sha'):assert r[fld]==saved[k][fld]
    print('recomputed',len(fits),'learners')
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='plan':practice_plan(*sys.argv[2:4])
    elif cmd=='fit':fitall()
    elif cmd=='relearn':verify_learners()
    else:execute_study(cmd,sys.argv[2],int(sys.argv[3]))

