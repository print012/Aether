"""Independent task-specific observations derived solely from the measured archive."""
from common import *
from metrics import travel,spans,unit,dot,angle,anatomy,corr
from judge import assess
def flights(x):
    n=len(x);loads=x[:,[0,1,8,9]].reshape(n,2,2)
    sole=x[:,16:18].min(1);noLoad=loads.max((1,2))<1
    free=noLoad&(sole>.001)&np.r_[False,sole[:-1]>.001]
    result=[]
    for a,b in spans(free):
        if b-a<4:continue
        window=loads[b:b+30].min(1)
        who=np.flatnonzero(window.max(1)>=30)
        i=int(who[0]) if len(who) else None
        leg=None;t=None;peak=0.;dur=0
        if i is not None and (window[i]>=30).sum()==1:
            t=b+i;leg=int(window[i].argmax());f=loads[t:t+45].min(1)
            z=(f[:,leg]>=30)&(loads[t:t+45,:,1-leg].max(1)<5.)
            dur=next((int(k) for k in np.flatnonzero(~z)),len(z))
            if dur:peak=f[:dur,leg].max()
        result.append(dict(a=a,b=b,seconds=(b-a)*.005,gapMax=sole[a:b].max(),noLoadMax=loads[a:b].max(),
          leg='LR'[leg] if leg is not None else None,land=t,streak=dur*.005,peak=peak,valid=bool(dur>=12 and peak>=200.)))
    return result
def sequence(items):
    high=run=0;prev=None
    for ev in items:
        if not ev['valid']:run=0;prev=None;continue
        if prev and ev['leg']!=prev['leg'] and 28<=ev['land']-prev['land']<=120:run+=1
        else:run=1
        high=max(high,run);prev=ev
    return high
def summary(x,m,spec,cmd):
    n=len(x);y=travel(cmd)[1][:n];fwd=dot(x[:,23:26:2],unit(y));load=x[:,[0,1,8,9]].reshape(n,2,2)
    slip=x[:,[2,3,10,11]].max(1)
    speeds=fwd;events=flights(x);poses,feet=anatomy(x);arm=poses[:,0]-poses[:,1]
    total=load.sum(2);sv=(load.min(1)>30);wing=(load.max(1)<5)
    areas=[]
    for ev in spec['events']:
        a=ev['start']*4;b=min(n,ev['end']*4)
        if b<=a:continue
        q=slice(a,b);z=fwd[q]
        h=[r for r in events if r['a']>=a and r['b']<=b and (r['land'] is None or r['land']<b)]
        ste=[r for r in m['steps'] if a<=r['off'] and r['land']<b]
        inds=np.stack([load[q].max(1)[:,i]<5 for i in range(2)],1)
        landmax=[]
        for row in ste:
            i=row['land'];leg=int(row['side']=='R')
            landmax.append(load[i:min(i+26,b),:,leg].max()/441.405855)
        az=arm[q]
        half=z[:len(z)//100*100].reshape(-1,100).mean(1) if len(z)>=100 else z
        areas.append(dict(tag=ev['tag'],a=a,b=b,completed=b==ev['end']*4,sec=(b-a)*.005,want=ev['speed'],actual=z.mean(),std=z.std(),minHalf=half.min(),maxHalf=half.max(),
            forward=float(z.sum()*.005),slip=slip[q].max(),rmsSlip=np.sqrt(np.mean(slip[q]**2)),overSlip=int((slip[q]>=.25).sum()),
            peakBW=total[q].max()/441.405855,p95BW=np.percentile(total[q],95)/441.405855,
            meanLandingBW=np.mean(landmax) if landmax else None,verticalRMS=np.sqrt(np.mean(x[q,24]**2)),
            verticalRangeMM=np.ptp(x[q,21])*1000,tilt=angle(x[q,57]).max(),chest=angle(x[q,66]).max(),
            arms=corr(az,feet[q]),armTravel=np.ptp(az),steps=len(ste),stepPass=sum(bool(r['passed']) for r in ste),
            cadence=60*(len(ste)-1)/((ste[-1]['off']-ste[0]['off'])*.005) if len(ste)>1 and ste[-1]['off']>ste[0]['off'] else None,
            clearance=min([r['sole'] for r in ste],default=None),lift=min([r['lift'] for r in ste],default=None),
            doubleSupport=sv[q].all(1).mean(),flightRatio=wing[q].all(1).mean(),nFlights=len(h),flightMs=sum(r['b']-r['a'] for r in h)*5,
            alternating=sequence(h),validLandings=sum(t['valid'] for t in h)))
    maxIndex=int(slip.argmax());bad=np.flatnonzero(slip>=.25)
    violations=[]
    for row in m['steps']:
        if not row['passed']:violations.append([row['index'],row['side'],row['off']*.005,[k for k,v in row['gates'].items() if not v]])
    geom=m.get('geometry',{}).get('during',{})
    gap=min((v['minMm'] for k,v in geom.items() if k!='shoulderAttachment'),default=None)
    turns=[s['actualTurn'] for s in m['segments'] if s['tag']=='halfTurn']
    turnOK=len(turns)==sum(e['tag']=='halfTurn' for e in spec['events']) and all(170<=abs(t)<=190 for t in turns)
    old=m['passed'];geo=gap is not None and gap>=0
    cruise=next((a for a in areas if a['tag']=='cruise'),None)
    race=next((a for a in areas if a['tag']=='race'),cruise)
    validRun=bool(race and race['completed'] and race['sec']>=6 and race['actual']>=1.8 and race['alternating']>=8 and race['slip']<.25)
    faults=m['failed'].copy()
    if not geo:faults.append('geometry')
    if not turnOK:faults.append('turns')
    strict=bool(old and geo and turnOK)
    top=bool(strict and cruise and cruise['completed'] and cruise['sec']>=6 and 1.1<=cruise['actual']<=1.4 and cruise['flightRatio']==0)
    return dict(measured=areas,flights=events,flightCount=len(events),maxAlternations=sequence(events),
        firstOverSlip=(bad[0]+1)*.005 if len(bad) else None,peakSlipT=(maxIndex+1)*.005,overSlipSamples=len(bad),badSteps=violations,
        geometryGap=gap,turns=turns,strict=strict,walkTarget=top,runPlatform=validRun,allFailures=faults,turnOK=turnOK,geo=geo,
        cruiseV=None if not cruise or not cruise['completed'] else cruise['actual'],raceV=None if not race or not race['completed'] else race['actual'])
def compute(r,spec,geo=True):
    m=assess(r,spec,geo)
    m.update(summary(r['raw'],m,spec,r['command']))
    return m
def line(m):
    a=m['cruiseV'];s=' '.join([m['uid'],str(m['strict']),'%.4f'%(a or 0.),'%d/%d'%(m['nPass'],m['nSteps']),'slip %.3f'%m['maxStepSlip'],'h %.1f'%(1000*m.get('minClear',0.)),'yaw %.2f'%m.get('yawRMSE',0.),'gap %.2f'%(m['geometryGap'] or 0.),','.join(m['allFailures'])]);return s
if __name__=='__main__':
    from register import attach
    attach()
    for folder in sys.argv[1:]:
        with np.load(pathlib.Path(folder)/'real.npz') as f:
            m=compute(f,json.loads((pathlib.Path(folder)/'spec.json').read_bytes()))
        print(line(m))
