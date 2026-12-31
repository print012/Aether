"""Independent frozen follow-up on public, zero-margin starts. No previous assessment used as a sample or a test."""
from campaign import launchconfig
from proof import *
from startlab import source
import fastdeploy,proof,paths
from functools import lru_cache
from lanebend import lane
HOME=D/'stride';G='Stride';RELEASE=D/'harbor.json'
ALGORITHMS={'Main':'Harbor','Dash':'Harbor','Straight':'Harbor','OldStraight':'Gale','Lane':'Harbor','OldLane':'Gale','Hard':'Harbor','OldHard':'Gale'}
ALL=[(arm,i,leg)for i in range(16)for leg in (1,-1)for arm in ALGORITHMS]
PRE=['models/Scull/PostureFit.json','models/Scull/PostureCheck.json']
def commands(key,group=G):
    arm,i,leg=key
    if arm in ('Main','Dash'):return paths.mission(arm,group,i,leg)
    g=paths.rng(group,i,'same-three');r=g.uniform
    cfg=paths.WIND['joint'].copy()
    cfg.update(second=1.804+.244*(i+r(.15,.85))/16.,rate=r(.209,.24),brake=r(.202,.234),hold=r(6.05,6.46),sporthold=r(6.56,7.18),dwell=r(1.33,1.65),turnspeed=.307)
    s,c=paths.make(group,i,leg,**cfg)
    s,c=paths.intermission(s,c,i,r)
    s,c=paths.runway(s,c)
    direct=leg*(1-2*(i%2))
    if arm.endswith('Lane'):s,c=lane(s,c,r(.095,.112)*direct)
    elif arm.endswith('Hard'):s,c=paths.steer(s,c,r(.160,.214)*direct)
    return s,c
def task(key):
    s,c=commands(key)
    return dict(key=list(key),sha=ahash(c),frames=len(c)*4,ss=hashlib.sha256(json.dumps(s,sort_keys=True,default=canon).encode()).hexdigest())
def locate(key):
    arm,i,leg=key
    return HOME/arm/(G+f'{i:03d}_'+('L' if leg>0 else 'R'))
def proof_grade(m,x,s,arm):
    def tag(k):return next((v for v in m['measured']if v['tag']==k and v['completed']),None)
    a=tag('intermediate');r=tag('race')
    mid=next((e['speed'] for e in s['events']if e['tag']=='intermediate'),None)
    span=None;lateral=None;end=None;speed=None
    if r:
        left,right=r['a'],r['b'];speed=r['actual']
        ang=np.unwrap(np.arctan2(x[left:right,23],x[left:right,25]))
        span=float(np.degrees(np.ptp(np.convolve(ang,np.ones(52)/52,'valid'))))
        dx=x[left:right,20]-x[left-1,20]
        end=dx[-1]*1000;lateral=max(abs(dx))*1000
    overlap=m['expandedGap']['sinceResetMm']<0 or m['prefixGap']<0 or m['initialGap']<0 or x[:,[6,14]].any()
    okMid=mid is None or (a is not None and abs(a['actual']-mid)<=.075)
    okArc=not arm.endswith(('Lane','Hard')) or (span is not None and span>=8.)
    okLat=not arm.endswith('Lane') or (end is not None and end*np.sign(s['steering']['rate'])>=300)
    okFast=arm!='Dash' or (speed is not None and speed>=2.)
    gates=dict(fromZero=not overlap,middleRequest=okMid,turnRange=okArc,travelSide=okLat,fastTarget=okFast)
    complete=bool(m['mixed']and all(gates.values()))
    assert complete==bool(m['fromReset']and okArc and okMid and okLat and okFast)
    return dict(combined=complete,steady=bool(m['mixed']and okArc and okMid and okLat and okFast),reset=m['fromReset'],stableMixed=m['mixed'],
                clearStart=not bool(overlap),goal=mid,mid=a['actual'] if a else None,velocity=speed,angle=span,lateralMM=lateral,endMM=end,
                passed200=bool(complete and speed>=2.),extra=[k for k,passed in gates.items()if not passed])
def freeze():
    assert not HOME.exists()
    p=launchconfig('Motor');confirm(p['libraries'])
    r=read(RELEASE)
    assert r['sha']==sha(r['weight']) and r['src']==sha(r['actor']+'.c') and r['parent']==sha('models/Gale.npz')
    b=source(G,16,PRE)
    a=read('release.json')['Gale'];strategies={k:[m['weight'],m['actor']]for k,m in [('Gale',a),('Harbor',r)]}
    deps=['docs/STRIDE_PLAN.md','stride.py','public/frozen.json','harbor.json','independent.py','startlab.py','lanebend.py','shelter.py','scull.py','scullblend.py','spindev.py','origin/plan.json','frequency/reg.json','replication/reg.json',*PRE,r['weight'],r['actor']+'.c',build(r['actor'])]
    tasks=[task(k)for k in ALL];HOME.mkdir()
    dump(HOME/'plan.json',dict(**b,models=strategies,assign=ALGORITHMS,n=len(ALL),tasks=tasks,pins=pinned(deps),utc=time.time()))
    dump(HOME/'seal.json',dict(sha=sha(HOME/'plan.json'),utc=time.time()))
    print('Stride roots',len(b['q0']),'examined',b['examined'],'n',len(ALL),'sha',sha(HOME/'plan.json'),flush=True)
@lru_cache(maxsize=1)
def bind():
    p=read(HOME/'plan.json');groups[G]=p['seeds']
    def fingerprint(group,key):
        if group==G:return p['q0'][key]
        return reset_fingerprint(group,key)
    fastdeploy.reset_fingerprint=proof.reset_fingerprint=fingerprint
    return p
def sync():
    p=bind();base=launchconfig('Motor');confirm(base['libraries']);confirm(p['pins'])
    assert read(HOME/'seal.json')['sha']==sha(HOME/'plan.json') and p['assign']==ALGORITHMS
    assert [task(k)for k in ALL]==p['tasks'] and p['n']==256
    return p
def worker(arg):
    key,mode=arg;arm=key[0];p=bind();d=locate(key)
    wp,actor=p['models'][p['assign'][arm]];s,c=commands(key)
    assert task(key)==p['tasks'][ALL.index(key)]
    v=run(d,wp,actor,s,c)if mode=='run'and not (d/'verified.json').exists()else verify(d,wp,actor,s,c,filesOnly=mode=='hash')
    with np.load(d/'real.npz',allow_pickle=False)as file:grade=proof_grade(read(d/'score.json'),file['raw'],s,arm)
    return dict(**v,joint=grade,sha=sha(d/'verified.json'))
def execute(mode,jobs):
    p=sync()
    if mode=='verify':
        again=source(G,16,PRE)
        equal(again,{k:p[k] for k in again})
    t0=time.time();rows=launch([(k,mode)for k in ALL],worker,jobs)
    report=dict(n=len(rows),steps=sum(r['steps']for r in rows),seal=sha(HOME/'plan.json'),checks=[dict(key=list(k),sha=v['sha'],joint=v['joint'])for k,v in zip(ALL,rows)])
    if mode=='run'and not (HOME/'results.json').exists():dump(HOME/'results.json',dict(**report,start=t0,done=time.time()))
    ref=read(HOME/'results.json');equal(report,{k:ref[k] for k in report})
    for arm in ALGORITHMS:
        q=[r['joint']for r in report['checks']if r['key'][0]==arm]
        print(arm,len(q),{k:sum(a[k]for a in q)for k in ['combined','steady','stableMixed','clearStart','passed200']},flush=True)
    print('OK',mode,'steps',report['steps'],'elapsed',round(time.time()-t0,1),flush=True)
def independent_check(d):
    import independent
    bind()
    return independent.safe(d)
def extra(jobs):
    path=D/'evidence/independent_stride.jsonl';done=set()
    if path.exists():done.update(json.loads(s)['path']for s in path.read_text(encoding='utf8').splitlines())
    tasks=[locate(k)for k in ALL if locate(k).relative_to(D).as_posix()not in done]
    with path.open('a',encoding='utf8')as f,cf.ProcessPoolExecutor(jobs)as pool:
        for j,v in enumerate(pool.map(independent_check,tasks)):
            print(json.dumps(v),file=f,flush=True)
            if j%12==0 or j+1==len(tasks):print('Python',j+1,len(tasks),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if 'freeze'in sys.argv:freeze()
    for k in ('run','verify','hash'):
        if k in sys.argv:execute(k,int(sys.argv[1]))
    if 'extra'in sys.argv:extra(int(sys.argv[1]))
