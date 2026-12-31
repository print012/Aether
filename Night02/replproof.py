"""Evidence interface. The first simulation emits exactly one action for each physical sample.
Two independent fresh resets follow: a control-only integration with a second contact clock,
and a new neural simulation without access to the original actions. The full state never transfers."""
from common import *
from repldeploy import execute,repeat_nn
from strict import mixed
from markcheck import assess_foot
from trial import model_sha,MODEL_SHA
from build import build
import concurrent.futures as cf
import shutil
def read(p):return json.loads(pathlib.Path(p).read_bytes())
def ahash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def archive(r):
    # Exact 272 columns plus controls, L2 state and the SHA of regenerable neural diagnostics.
    return {**{k:v for k,v in r.items() if k not in ('obs','mu')},'obsDigest':ahash(r['obs']),'muDigest':ahash(r['mu'])}
def inline_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {key:(v.item() if not v.ndim else v) for key,v in f.items()}
def canon(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,pathlib.Path):return str(x)
    raise TypeError(str(type(x)))
def equal(x,y):
    a,b=[json.dumps(z,sort_keys=True,default=canon,allow_nan=False)for z in (x,y)]
    assert a==b, (len(a),len(b),next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]),None))
def health():
    if (D/'watch.stop').exists() or time.time()>END:return
    while True:
        with open('logs/guard.jsonl','rb') as f:
            f.seek(max(0,os.path.getsize(f.name)-4096))
            z=json.loads(f.readlines()[-1])
        if time.time()-z['utc']>65:raise RuntimeError('telemetry missing')
        if z['action']=='normal':return
        if z['action']=='throttle':time.sleep(2);return
        if time.time()>END-180:raise RuntimeError('late pause')
        time.sleep(5)
def result(r,s,learning=None):
    m=mixed(r,s)
    if learning is not None and learning.get('test'):
        g=assess_foot(learning,r,m)
        m['footwork']=g
    return m
def run(folder,wp,actor,s,c,learning=None):
    health();folder=pathlib.Path(folder);wp=pathlib.Path(wp)
    if (folder/'verified.json').exists():raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    start=time.time()
    dump(folder/'spec.json',s)
    e=world()
    r=execute(e,wp,actor,s,c);n=len(r['raw']);t1=time.time()
    # No reduced-precision physics record. Retain every integration sample.
    with (folder/'real.npz').open('wb') as f:np.savez(f,**archive(r))
    if learning is not None:
        assert learning['executed']==n and bool(learning['failed'])==(r['terminal']>=0)
        assert np.array_equal(learning['cmd'],r['command'])
        with (folder/'decisions.npz').open('wb') as f:np.savez(f,**{k:v for k,v in learning.items()if k not in ['spec','wall']})
    t2=time.time();m=result(r,s,learning);t3=time.time()
    dump(folder/'score.json',m)
    steps=repeat_nn(world(),actor,wp,r,c)
    assert steps==(n+3)//4
    files={p.name:sha(p) for p in folder.glob('*') if p.suffix in ['.npz','.json']}
    assert sha(wp)==r['weightSHA']
    meta=dict(uid=s['uid'],network=actor,weights=r['weightSHA'],world=MODEL_SHA,files=files,steps=n,nnTicks=steps,
        intent=s['intentSHA'],seed=r['seed'],initial=r['q0SHA'],actualCtrl=ahash(r['raw'][:,181:225]),
        exactControlOnly=True,exactFreshPolicy=True,contactClocks=2,preSpeedChecked=True,rawColumns=272,
        actionPhysicsSec=t1-start,saveSec=t2-t1,independentPhysicsAndScoringSec=t3-t2,policyRecheckAndHashSec=time.time()-t3,
        decisionSeconds=learning['wall'] if learning is not None else 0.,started=start,completed=time.time(),
        completedCourse=m['safety']['full'],mixed=m['mixed'],runOK=m['runOK'],strictOld=m['strict'],stepsCount=m['nSteps'],
        rollPeakMM=m['rollPeakMM'],peakSlip=m['slipAll'],application=m.get('footwork',{}).get('pass5'),failures=m['mixedFailures'])
    dump(folder/'verified.part',meta)
    os.replace(folder/'verified.part',folder/'verified.json')
    return meta
def verify(folder,wp,actor,s,c,learning=None,filesOnly=False):
    folder=pathlib.Path(folder);wp=pathlib.Path(wp);v=read(folder/'verified.json')
    assert v['weights']==sha(wp) and v['network']==actor and v['world']==MODEL_SHA
    for path,fingerprint in v['files'].items():assert sha(folder/path)==fingerprint,(folder,path)
    if filesOnly:return v
    equal(read(folder/'spec.json'),s)
    r=inline_npz(folder/'real.npz')
    assert r['seed']==groups[s['group']][s['root']] and r['q0SHA']==read(D/'replication/reg.json')['q0'][s['root']]
    assert v['steps']==len(r['raw']) and v['actualCtrl']==ahash(r['raw'][:,181:225])
    assert np.array_equal(c,r['command']) and ahash(c)==v['intent']==s['intentSHA']
    if learning is not None:
        d=inline_npz(folder/'decisions.npz')
        for k,x in d.items():assert np.array_equal(x,learning[k]),(folder,k)
    # Recompute all 272 columns and the decisions from externally regenerated input.
    e=world();a=execute(e,wp,actor,s,c)
    for k,value in archive(a).items():
        if k not in ('wall','timingUs'):assert np.array_equal(value,r[k]),(folder,k)
    m=result(r,s,learning)
    equal(m,read(folder/'score.json'))
    assert v['mixed']==m['mixed'] and v['failures']==m['mixedFailures']
    return v
def pinned(files):
    return {str(pathlib.Path(f).relative_to(D)) if pathlib.Path(f).is_absolute() else str(f):sha(f) for f in files}
def confirm(pins):
    for name,ref in pins.items():assert sha(D/name)==ref,('changed',name)
def launch(tasks,worker,jobs=8):
    reported=[];t=time.time()
    with cf.ProcessPoolExecutor(jobs) as pool:
        for i,m in enumerate(pool.map(worker,tasks,chunksize=1)):
            reported.append(m)
            if i==0 or (i+1)%12==0 or i+1==len(tasks):
                print('completed',i+1,len(tasks),'elapsed',round(time.time()-t,2),'samples',sum(q['steps']for q in reported),
                    'mixed',sum(q['mixed']for q in reported),'app',sum(bool(q.get('application'))for q in reported),flush=True)
    return reported

