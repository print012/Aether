"""Dedicated perturbation test. Never counted as an unassisted gait."""
from proof import *
from paths import mission
import gustloop as gl
from diagnose import sequence
from metrics import unit,dot,travel
from deploy import ptr
import ctypes as ct
auditlib=ct.CDLL(str(build('loadcheck')))
def commands(group,i,leg,level):
    s,c=mission('Main',group,i,leg)
    ev=next(v for v in s['events'] if v['tag']=='race')
    a=ev['start']*4+438+(i*37)%104;b=a+16
    wind=np.zeros((len(c)*4,3))
    # Lateral impulses alternate sign, for both leading legs and multiple contact phases.
    wind[a:b,0]=leg*(1-2*(i%2))*level*(1.-np.cos(2.*np.pi*(.5+np.arange(16))/16))
    s=dict(s,scenario='stress',pulseSHA=ahash(wind),begin=a,end=b,meanN=level)
    return s,c,wind
def report(r,s):
    x=r['raw'];n=len(x)
    e=world();e.reset(dict(seed=r['seed']));m=e.model;tmp=mj.MjData(m)
    assert model_sha(m)==MODEL_SHA and np.array_equal(r['q0'],e.data.qpos)
    assert ahash(r['pulse'])==s['pulseSHA']
    gl.validate(r,e,r['pulse'])
    out=np.zeros(8+2*n)
    rc=auditlib.certify(ct.c_void_p(m._address),ct.c_void_p(e.data._address),ct.c_void_p(tmp._address),ptr(x),n,ptr(out),ptr(r['pulse']))
    assert rc==0 and not e.data.warning.number.any()
    pre=out[8:].reshape(-1,2)
    score=mixed(r,s,e,externalAudit=(out[:8],pre))
    a=s['begin'];b=s['end']
    slip=np.maximum(x[:,[2,3,10,11]].max(1),pre.max(1))
    race=next(q for q in score['measured'] if q['tag']=='race')
    hits=0;vel=None;side=None;lateSlip=None;settled=None
    # Recovery is checked on an entire 1 s window, never a peak or a single stance.
    def window(t):
        items=[z for z in score['flights'] if z['a']>=t and z['b']<=t+200 and z['land'] is not None and z['land']<t+200]
        return sequence(items),x[t:t+200,25].mean(),abs(x[t:t+200,23]).max(),slip[t:t+200].max()
    def quality(p):
        hits,vel,side,lateSlip=p
        return hits>=3 and abs(vel-race['want'])<=.04 and side<=.24 and lateSlip<.25
    if race['b']>=b+600:
        hits,vel,side,lateSlip=window(b+400)
        settled=next((int(t-b)*5 for t in range(b,b+401,4) if quality(window(t))),None)
    resetOK=bool(hits>=3 and quality((hits,vel,side,lateSlip)))
    safe=all(v for k,v in score['safety'].items() if k!='noAssist')
    score['perturbation']=dict(start=a,end=b,peakN=np.max(abs(r['pulse'])),impulseNs=np.sum(r['pulse'][:n],axis=0)*.005,
        firstRecoveredMs=settled,lateAlternating=hits,lateV=vel,lateSide=side,lateSlip=lateSlip,lateOK=resetOK,
        settledComplete=bool(safe and score['turnOK'] and score['gates']['stop']),
        resumed=bool(safe and score['turnOK'] and score['gates']['stop'] and resetOK),fullPeak=slip.max(),
        allGeometry=score['mixedGates']['expandedGeometry'] and score['mixedGates']['geometry'],
        exactExternalSchedule=True,unexpectedExternal=False)
    return score
def execute_case(loc,wp,actor,group,i,leg,level,action='run'):
    health();loc=pathlib.Path(loc)
    s,c,wind=commands(group,i,leg,level)
    if action=='run' and (loc/'verified.json').exists():action='hash'
    if action=='hash':return verify(loc,wp,actor,None,None,filesOnly=True)
    t=time.time();r=gl.execute(world(),wp,actor,s,c,wind);m=report(r,s)
    if action=='run':
        loc.mkdir(exist_ok=True,parents=True)
        gl.repeat_nn(world(),actor,wp,r,c,wind)
        dump(loc/'spec.json',s);dump(loc/'score.json',m)
        with open(loc/'real.npz','wb') as f:np.savez(f,**archive(r))
        v=dict(uid=s['uid'],weights=sha(wp),network=actor,steps=len(r['raw']),mixed=False,world=MODEL_SHA,completedCourse=m['safety']['full'],
            exactFreshPolicy=True,exactControlOnly=True,contactClocks=2,preSpeedChecked=True,externalSchedule=s['pulseSHA'],
            files={p.name:sha(p)for p in loc.glob('*')if p.suffix in ('.npz','.json')},perturbation=m['perturbation'],wall=time.time()-t)
        dump(loc/'verified.part',v);os.replace(loc/'verified.part',loc/'verified.json')
        return v
    v=verify(loc,wp,actor,None,None,filesOnly=True)
    equal(read(loc/'spec.json'),s)
    orig=inline_npz(loc/'real.npz')
    for k,val in archive(r).items():
        if k not in ('wall','timingUs'):assert np.array_equal(val,orig[k]),(loc,k)
    equal(report(orig,s),read(loc/'score.json'))
    return v
if __name__=='__main__':
    for level in [85,170]:
        args=(D/'tmp'/('Gust%d'%level),'models/AltBrake/best.npz','actorAlt','Practice',4,1,level)
        v=execute_case(*args)
        print(v['perturbation'],flush=True)
        execute_case(*args,'verify')

