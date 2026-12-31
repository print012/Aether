"""Night02 mixed-locomotion scoring. Only actual integrated samples and independent audit traces."""
from common import *
from deploy import ptr
from build import build
from metrics import spans,anatomy,corr
from diagnose import compute
from clearance import gaps
from bodygaps import fullgap
from trial import validate,model_sha,MODEL_SHA
import ctypes as ct
check=ct.CDLL(str(build('audit')))
def restart(e,seed):
    e.reset(dict(seed=int(seed)))
def certify(e,r):
    restart(e,r['seed']);m=e.model;tmp=mj.MjData(m);x=r['raw']
    assert model_sha(m)==MODEL_SHA and np.array_equal(r['q0'],e.data.qpos)
    validate(r,e)
    assert e.data.time==0 and not e.data.qvel.any() and not e.native.events
    out=np.zeros(8+2*len(x))
    rc=check.certify(ct.c_void_p(m._address),ct.c_void_p(e.data._address),ct.c_void_p(tmp._address),ptr(x),len(x),ptr(out))
    assert rc==0 and not e.data.warning.number.any()
    return out[:8],out[8:].reshape(-1,2)
def quality(x,a,b):
    x=x[a:b]
    poses,feet=anatomy(x)
    bw=x[:,[0,1,8,9]].reshape(-1,2,2).sum(2)/441.405855
    def rom(i,j):return np.degrees(np.ptp(x[:,[i+87,j+87]],0))
    return dict(knee=rom(33,40),hip=rom(30,37),ankle=rom(34,41),elbow=rom(17,26),shoulder=rom(15,24),
        peakBW=bw.max(),p95BW=np.percentile(bw,95),maxLoadingBwSec=np.diff(bw,axis=0).max(initial=0.)*200,
        penMM=x[:,[7,15]].max()*1e3,comZmm=np.ptp(x[:,21])*1000,comVrms=np.mean(x[:,24]**2)**.5,
        corr=corr(poses[:,0]-poses[:,1],feet),armM=np.ptp(poses,0),powerAbsW=np.abs(x[:,225:269]*x[:,137:181]).sum(1).mean())
def mixed(r,s,e=None,externalAudit=None):
    if e is None:e=world()
    audit,pre=certify(e,r) if externalAudit is None else externalAudit;score=compute(r,s)
    x=r['raw'];n=len(x);cmd=r['command'];steps=score['steps'];on=int(4*np.flatnonzero(cmd[:,0]>.02)[0])
    load=np.stack((x[:,:2],x[:,8:10]),axis=1)
    hi=load.max(1);lo=load.min(1);slip=np.maximum(pre,np.maximum(x[:,2:4],x[:,10:12]))
    if externalAudit is None:assert not x[:,19].any()
    else:assert 'pulse' in r and s['scenario']=='stress'
    errors=[];worst=0;minPlant=1e9;minSupport=1e9
    for j,z in enumerate(steps):
        a=z['off'];b=z['land'];i=int(z['side']=='R');opp=1-i
        def streak(leg,t0,t1,dual=False):
            g=lo[t0:t1,leg]>=30
            if not dual:g&=hi[t0:t1,1-leg]<5
            ranges=[(v-u,u) for u,v in spans(g) if lo[t0+u:t0+v,leg].max(initial=0)>=200]
            return max(ranges,default=(0,10**6))
        # Support must occur during this specific unload. Landing must support the next swing.
        dur,_=streak(opp,a,b)
        same=steps[j+2]['off'] if j+2<len(steps) else n
        plant,_=streak(i,b,same,j==len(steps)-1)
        lag=next((u for u,v in spans(lo[b:same,i]>=30) if v-u>=12 and lo[b+u:b+v,i].max()>=200),10**6)
        end=steps[j+1]['land'] if j+1<len(steps) else n
        # Landing impact establishes stance, followed by opposite takeoff.
        inc=np.flatnonzero(lo[b:same,i]>=30)
        drift=slip[b:same,i].sum()*.005;worst=max(worst,drift)
        minPlant=min(minPlant,plant);minSupport=min(minSupport,dur)
        tags={k:v for k,v in z['gates'].items() if k not in ['plant','singleSupport','drift']}
        tags.update(support=dur>=12,weight=plant>=12 and len(inc)>0 and inc[0]<30 and lag<=32,contactDistance=drift<.05)
        faults=[k for k,v in tags.items() if not v]
        z.update(supportMs=dur*5,weightMs=plant*5,rollMm=drift*1000,mixedFails=faults)
        if faults:errors.append([j+1,z['side'],a,faults])
    if steps:
        i=int(steps[0]['side']=='R')
        for k in range(2):
            t1=next((z['off'] for z in steps if int(z['side']=='R')==k),n)
            worst=max(worst,slip[on:t1,k].sum()*.005)
    stabilityGap=gaps(x[max(0,on-20):on,80:131],e)[:,:9].min(initial=.12)*1000
    prefixGap=min([t['minMm'] for k,t in score['geometry']['prefix'].items() if k!='shoulderAttachment']+[stabilityGap])
    initialMin=min(score['geometry']['initialMm'][:9])
    both=score['gates'].copy();both['allSteps']=bool(steps and not errors)
    both['slip']=slip.max()<.25
    both['rollDistance']=worst<.05
    both['geometry']=bool(score['geo'] and stabilityGap>=0 and not x[on-20:,[6,14]].any())
    turnCmd=[a for a in s['events'] if a['tag']=='halfTurn']
    both['turns']=score['turnOK'] and all(t*c['rate']>0 for t,c in zip(score['turns'],turnCmd))
    platform={};stats={}
    for q in score['measured']:
        tag=q['tag'];a=q['a'];b=q['b']
        q['preSlip']=pre[a:b].max();q['peakAll']=slip[a:b].max();q['overAll']=int((slip[a:b].max(1)>=.25).sum())
        if tag in ('cruise','race','toRun','toWalk','walkAgain','midOut','return'):
            platform[tag]=q;stats[tag]=quality(x,a,b)
    walk=platform.get('cruise');run=platform.get('race')
    if s['scenario'] in ['joint','course']:
        both['fastWalk']=bool(walk and walk['completed'] and walk['sec']>=6 and walk['actual']>=1.10 and walk['actual']<=1.4 and walk['flightRatio']==0)
    if s['scenario']=='joint':
        both['route']=bool(walk and run and 'walkAgain' in platform and len(turnCmd)>=2 and 'curve0' in [t['tag'] for t in s['events']])
        both['running']=bool(run and run['completed'] and run['sec']>=6 and run['actual']>=1.80 and run['alternating']>=8)
        both['backToWalk']=bool('walkAgain' in platform and platform['walkAgain']['completed'] and platform['walkAgain']['flightRatio']==0 and .96<=platform['walkAgain']['actual']<=1.4)
    zz,ii=fullgap(np.vstack([r['q0'],x[:,80:131]]),e)
    g0=max(0,on-19)
    ix=int(zz[g0:].argmin()+g0)
    score['expandedGap']=dict(minMm=zz[ix]*1000,pair=[int(ii[ix]//100),int(ii[ix]%100)],frame=ix-1,violations=int((zz[g0:]<0).sum()),sinceResetMm=zz.min()*1000)
    both['expandedGeometry']=bool(zz[ix]>=0)
    if s['scenario']=='interval':
        first=next((v for v in score['measured'] if v['tag']=='race'),None)
        second=next((v for v in score['measured'] if v['tag']=='secondRace'),None)
        returns=[v for v in score['measured'] if v['tag']=='walkAgain']
        both['running']=all(v and v['completed'] and v['actual']>=1.8 and v['alternating']>=8 and v['sec']>=6 for v in [first,second])
        both['backToWalk']=len(returns)==2 and all(v['completed'] and .96<=v['actual']<=1.4 and v['flightRatio']==0 for v in returns)
        both['intervalEntry']=bool(walk and walk['completed'] and 1.10<=walk['actual']<=1.4 and walk['flightRatio']==0)
    if s['scenario']=='relayMarks':
        both['fastWalk']=bool(walk and walk['completed'] and walk['sec']>=6 and 1.10<=walk['actual']<=1.4 and walk['flightRatio']==0)
        both['running']=bool(run and run['completed'] and run['sec']>=6 and run['actual']>=1.80 and run['alternating']>=8)
        both['route']=bool('walkAgain' in platform and platform['walkAgain']['completed'] and platform['walkAgain']['flightRatio']==0 and .96<=platform['walkAgain']['actual']<=1.4 and len(turnCmd)==1)
    if s['group'] in ('Clean','Spots','Balance'):
        both['fromZero']=bool(zz.min()>=0 and min(prefixGap,initialMin)>=0 and not x[:,[6,14]].any())
    passed=all(both.values())
    runOk=False
    if run and run['completed']:
        a=run['a'];b=run['b'];g=gaps(x[a:b,80:131],e)[:,:9].min()
        runOk=bool(run['sec']>=6 and run['actual']>=1.8 and run['alternating']>=8 and run['peakAll']<.25 and g>=0 and not x[a:b][:,[4,5,12,13,19]].any() and x[a:b,81].min()>=.55 and max(run['tilt'],run['chest'])<25 and (run['clearance'] or 0)>=.03 and (run['lift'] or 0)>=.03)
    score.update(mixed=passed,mixedGates=both,mixedFailures=[k for k,v in both.items() if not v],stepErrors=errors,
        audit=audit,slipAll=slip.max(),rollPeakMM=worst*1000,supportMs=minSupport*5,plantMs=minPlant*5,
        steadyStartGap=stabilityGap,prefixGap=prefixGap,initialGap=initialMin,fromReset=bool(passed and zz.min()>=0 and min(prefixGap,initialMin)>=0 and not x[:,[6,14]].any()),
        runOK=runOk,quality=stats)
    return score
def report(m):
    from collections import Counter
    print(m['uid'],m['mixedFailures'],Counter(k for *_,fs in m['stepErrors'] for k in fs),
          np.round([m['slipAll'],m['rollPeakMM'],m['supportMs'],m['plantMs'],m['steadyStartGap'],m['geometryGap'] or 0,m['vRMSE'],m['maxPlace']],4))
if __name__=='__main__':
    from fastdeploy import make
    for p in sorted((D/'runs').glob('joint_Practice*'))[:2]:
        with np.load(p/'real.npz') as f:r={k:f[k].item() if not f[k].ndim else f[k] for k in f.files}
        s,c=make('Practice',int(r['root'][-3:]),r['first'],**json.loads((D/'release.json').read_bytes())['Wind']['joint'])
        report(mixed(r,s))





