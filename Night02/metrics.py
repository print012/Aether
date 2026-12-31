"""Recompute all evidence from one file. Positional units m, temporal s, angular reports degrees."""
import numpy as np
def spans(arr):
    idx=np.nonzero(np.diff(np.r_[False,arr,False].astype(int)))[0]
    return list(zip(idx[::2],idx[1::2]))
def longest(v):
    return max((j-i for i,j in spans(v)),default=0)
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def norm(x):return np.linalg.norm(x,axis=-1)
def angle(d):return np.degrees(np.arccos(np.clip(d,-1,1)))
def unit(q):return np.stack([np.sin(q),np.cos(q)],axis=-1)
def dot(x,y):return (x*y).sum(-1)
def stats(a):
    a=np.asarray(a)
    if not a.size:return None
    return dict(mean=a.mean(),min=a.min(),max=a.max(),rms=np.sqrt((a*a).mean()),p95=np.quantile(a,.95))
def anatomy(x):
    hip=x[:,53:62].reshape((-1,3,3));chest=x[:,62:71].reshape((-1,3,3))
    feet=x[:,29:35].reshape((-1,2,3));hands=x[:,74:80].reshape((-1,2,3))-x[:,None,71:74]
    pos=np.einsum('ijk,ik->ij',hands,chest[:,:,2])
    diff=np.einsum('ik,ik->i',feet[:,0]-feet[:,1],hip[:,:,2])
    return pos,diff
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>2 and a.std()>1e-12 and b.std()>1e-12 else None
def travel(cmd):
    # integrate command at 5ms, midpoint quadrature
    c=np.repeat(cmd,4,axis=0)
    targetYaw=np.cumsum(c[:,1])*.005
    targetXZ=np.cumsum(c[:,0,None]*unit(targetYaw-c[:,1]*.0025),axis=0)*.005
    return c,targetYaw,targetXZ
def score(r,brief=False):
    x=r['raw'];n=len(x);cmd=r['command']
    first=int(r['first']);root=str(r['root'])
    motion=np.flatnonzero(cmd[:,0]>.02)
    t0=int(motion[0]*4);stop=int(4*(motion[-1]+1))
    assert t0>=20 and 4*len(cmd)-stop>=400
    assert x.ndim==2 and x.shape[1]==272 and n>0 and n<=len(cmd)*4
    l2=np.repeat(r['l2'],4,axis=0)[:n]
    goal,tgtYaw,tgtXZ=travel(cmd)
    goal=goal[:n];tgtYaw=tgtYaw[:n];tgtXZ=tgtXZ[:n]
    cvel=x[:,23:26];speed=norm(cvel)
    com=x[:,20:23];path=com[:,::2]-com[min(n-1,t0-1),::2]
    yaw=np.arctan2(x[:,55],x[:,61]);tyaw=np.arctan2(x[:,64],x[:,70])
    pelvic=angle(x[:,57]);torso=angle(x[:,66]);pelY=x[:,81]
    forward=dot(cvel[:,::2],unit(tgtYaw))
    ax=np.degrees(wrap(yaw-tgtYaw));hx=np.degrees(wrap(tyaw-tgtYaw))
    loads=np.stack([x[:,:2],x[:,8:10]],axis=1)
    sl=np.stack([x[:,2:4],x[:,10:12]],axis=1)
    sole=x[:,16:18];foot=x[:,29:35].reshape(n,2,3)
    hands,feet=anatomy(x);hd=hands[:,0]-hands[:,1]
    timed=np.max(abs(x[:,18]-.005*(1+np.arange(n))))<1e-8
    full=n==len(cmd)*4 and int(r['terminal'])<0
    peakctrl=np.max(abs(np.diff(r['ctrl'],axis=0)),initial=0)
    safety=dict(full=full,timing=timed,finite=np.isfinite(x).all(),noAssist=x[:,19].max()==0,
                noIllegalContact=not x[:,[4,5,12,13]].any(),pelvis=pelvic.max()<25 and pelY.min()>=.55,torso=torso.max()<25,
                slew=peakctrl<=.0500001)
    quiet=n>t0 and loads[t0-20:t0].min()>=30 and speed[t0-20:t0].max()<=.05
    meta=dict(root=root,first='L' if first==1 else 'R',ticks=len(r['ctrl']),n=n,duration=n*.005,
        requestedSeconds=len(cmd)*.02,terminal=int(r['terminal']),safety=safety,quiet=quiet,
        preSpeed=speed[max(0,min(n,t0)-20):t0].max(),preLoad=loads[max(0,min(n,t0)-20):t0].min(),
        minY=pelY.min(),maxTilt=pelvic.max(),maxThorax=torso.max(),peakDelta=peakctrl,
        peakLoad=loads.sum(2).max(),minLoad=loads.sum(2).min(),
        rawSlipAll=sl.max((0,2)),maxPen=x[:,[7,15]].max(),maxActuatorNm=abs(x[:,225:269]).max(),
        position=path[-1],net=norm(path[-1]),target=tgtXZ[-1],errorEnd=norm(path[-1]-tgtXZ[-1]),
        actualEndYaw=np.degrees(yaw[-1]),targetEndYaw=np.degrees(tgtYaw[-1]),endYawErr=ax[-1],
        intendedStart=t0*.005,intendedStop=stop*.005,
        actionUs=stats(r['timingUs'][:,0]),physicsUs=stats(r['timingUs'][:,1]),wall=float(r['wall']))
    # Each unload must be present in BOTH clocks for at least 4 consecutive substeps.
    # Count all extra events after the anchor. Report unmatched clock events.
    times=[];clocks=[]
    for side in (0,1):
        ii=[]
        for clock in range(2):
            rr=[(i,j) for i,j in spans(loads[:,clock,side]<5) if j-i>=4 and j>t0]
            ii.append(rr)
        clocks.append(ii)
        for a,b in spans(loads[:,:,side].max(1)<5):
            if b-a>=4 and b>t0:times.append((a,b,side))
    times.sort();steps=[]
    # Swing-to-plant geometry and dynamic support. No resegmentation from successful samples.
    for index,(a,b,i) in enumerate(times):
        st=1-i
        peak=a+np.argmax(sole[a:b,i])
        side='LR'[i]
        nextSame=next((j for j,k,s in times[index+1:] if s==i),n)
        end=min(n-1,b+14)
        alpha=tgtYaw[peak];fwd=unit(alpha);lateral=unit(alpha+np.pi/2)
        s0=foot[max(a-1,0),st,::2];s1=foot[peak,st,::2];ankle=foot[end,i,::2]
        lift=sole[peak,i];bodylift=foot[a:b,i,1].max()-foot[max(0,a-15),i,1]
        adv=dot(ankle-foot[max(a-10,0),i,::2],fwd)
        support=loads[a:b,:,st];stanceDrift=norm(foot[a:b,st,::2]-s0).max()
        stanceSlip=sl[a:b,:,st].max()
        # full-length plant streak; allow the normal landing transient but no incidence beyond 160 ms.
        plantOK=loads[b:nextSame,:,i].min(1)>=30
        streaks=spans(plantOK)
        streak=max([h-g for g,h in streaks],default=0)
        lag=next((g for g,h in streaks if h-g>=40),None)
        t=a
        while t>0 and l2[t-1,11]==l2[peak,11] and l2[t-1,1]>0:t-=1
        h=peak
        while h+1<n and l2[h+1,11]==l2[peak,11]:h+=1
        if l2[peak,0]!=(1-2*i) or l2[peak,1]<=0:
            valid=False
        else:valid=True
        ztarget=l2[h,5+i]-l2[h,5+st]
        fdir=unit(l2[h,2]);ldir=unit(l2[h,2]+np.pi/2)
        delta=ankle-s1
        zland=dot(delta,fdir);xland=(1-2*i)*dot(delta,ldir)
        place=np.hypot(zland-ztarget,xland-.114)
        prog=dot(path[h]-path[t],fwd)
        hi=min(h+1,n);lo=max(0,t)
        body=dot(x[h,80:83:2]-x[t,80:83:2],fwd)
        tilt=pelvic[lo:hi].max()
        handSwing=(1-2*i)*(hd[min(n-1,b)]-hd[max(0,a-1)])
        gates=dict(alternating=(i==(index+(first<0))%2),phase=valid,landed=b<n,
                   singleSupport=support.min()>=30 and support.max()>=200,
                   clearance=lift>=.030,footLift=bodylift>=.03,
                   advance=adv>=.12,stanceSlip=stanceSlip<.25,drift=stanceDrift<.05,
                   plant=lag is not None and lag<=32,placement=place<=.06)
        steps.append(dict(index=index+1,side=side,off=a,land=b,peak=peak,phaseStart=t,phaseEnd=h,cycle=int(l2[peak,11]),flight=(b-a)*.005,
              sole=lift,lift=bodylift,advance=adv,stanceSlip=stanceSlip,drift=stanceDrift,
              stanceMin=support.min(),stanceMax=support.max(),plantTime=streak*.005,plantLag=None if lag is None else lag*.005,
              targetZ=ztarget,z=zland,width=xland,err=place,progCOM=prog,progPelvis=body,meanV=forward[a:b].mean(),
              peakTilt=tilt,handDelta=handSwing,contra=handSwing<0,gates=gates,passed=all(gates.values())))
    meta['nSteps']=len(steps);meta['nPass']=sum(v['passed'] for v in steps)
    meta['firstBadStep']=next(((q['index'],[k for k,v in q['gates'].items() if not v]) for q in steps if not q['passed']),None)
    meta['clocks']=clocks
    meta['agreement']=all(len(a)==len(b)==sum(1 for t,u,j in times if i==j) for i,(a,b) in enumerate(clocks))
    meta['phaseComplete']=all(s['cycle']==j for j,s in enumerate(steps)) and len(steps)==l2[-1,11]
    meta['firstFail']=int(r['terminal'])*.005 if int(r['terminal'])>=0 else None
    if not brief:meta['steps']=steps
    if steps:
        a=steps[0]['off'];b=steps[-1]['land'];active=slice(a,b)
        gap=np.zeros(n,dtype=bool)
        for l,r0 in zip(steps,steps[1:]):gap[l['land']:r0['off']]=True
        low=abs(forward)<.03
        meta.update(firstOffDelay=(a-t0)*.005,lastContactDelay=(b-stop)*.005,
            movingTime=(b-a)*.005,advPath=forward[active].sum()*.005,meanVel=forward[active].mean(),
            cadence=60*(len(steps)-1)/max(.005,(steps[-1]['off']-a)*.005),
            gapTime=gap.sum()*.005,gapLow=(low&gap).sum()*.005,gapLowFrac=(low&gap).sum()/max(1,gap.sum()),
            lowTime=low[active].sum()*.005,lowFrac=low[active].mean(),maxLow=longest(low[active])*.005,
            lowWorldZ=(abs(cvel[active,2])<.03).mean(),minForward=forward[active].min(),lowBack=(forward[active]<0).sum()*.005,
            maxSlip=sl[t0:].max(),slipClocks=sl[t0:].max((0,2)),slipRMS=stats(sl[active].max((1,2)))['rms'],
            stanceSlip=max(q['stanceSlip'] for q in steps),maxStanceDrift=max(q['drift'] for q in steps),
            minClear=min(q['sole'] for q in steps),minLift=min(q['lift'] for q in steps),minAdvance=min(q['advance'] for q in steps),
            maxPlace=max(q['err'] for q in steps),minPlant=min(q['plantTime'] for q in steps),
            minSupport=min(q['stanceMin'] for q in steps),minWidth=min(q['width'] for q in steps),
            minProg=min([q['progPelvis'] for q in steps[1:-1]],default=None),
            contra=sum(q['contra'] for q in steps)/len(steps),bilatBack=(hands[active].max(1)<0).mean(),
            armFootCorr=corr(hd[active],feet[active]),armVelCorr=corr(np.diff(hd[active]),np.diff(feet[active])),
            handSep=abs(hd[active]).max(),bodyYawMax=abs(ax[active]).max(),angY=abs(x[active,27]).max(),
            stepSides={s:{k:stats([q[k] for q in steps if q['side']==s]) for k in ['sole','lift','stanceMin','stanceMax','advance','flight','width','handDelta']} for s in 'LR'})
    # External-command tracking, including transition delays, no time warping.
    segs=[]
    edges=np.r_[0,np.flatnonzero((np.diff(cmd,axis=0)!=0).any(1))+1,len(cmd)]
    for i0,i1 in zip(edges,edges[1:]):
        a=int(i0*4);b=int(min(i1*4,n))
        if a>=n:break
        sel=slice(a,b);late=slice(min(a+240,a+(b-a)//2),b)
        segs.append(dict(start=a*.005,end=b*.005,duration=(b-a)*.005,v=cmd[i0,0],omega=cmd[i0,1],
            mean=forward[sel].mean(),steady=forward[late].mean(),steadyErr=forward[late].mean()-cmd[i0,0],
            vMin=forward[sel].min(),vMax=forward[sel].max(),meanYawErr=abs(ax[sel]).mean(),
            targetYawEnd=np.degrees(tgtYaw[b-1]),yawEnd=np.degrees(yaw[b-1]),yawErrEnd=ax[b-1],
            targetTurn=np.degrees(tgtYaw[b-1]-tgtYaw[max(0,a-1)]),
            turn=np.degrees(np.unwrap(yaw[max(0,a-1):b])[-1]-yaw[max(0,a-1)]),
            errXZ=norm(path[b-1]-tgtXZ[b-1]),rootEnd=path[b-1],targetEnd=tgtXZ[b-1]))
    meta['segments']=segs
    if n>t0:
        seg=slice(t0,min(stop,n))
        errs=forward[seg]-goal[seg,0]
        yawerrors=ax[seg]
        ep=norm(path[t0:]-tgtXZ[t0:])
        meta.update(vRMSE=np.sqrt(np.mean(errs**2)),vMAE=abs(errs).mean(),yawRMSE=np.sqrt(np.mean(yawerrors**2)),
            yawPeak=abs(yawerrors).max(),torsoYawRMSE=np.sqrt(np.mean(hx[seg]**2)),posPeak=ep.max(),
            maxSteadyError=max(abs(y['steadyErr']) for y in segs if y['v']>.02),vPeak=forward[seg].max(),
            vImpact=np.max(abs(cvel[seg,1])),peakJointRate=np.max(abs(x[seg,137:181])),
            rmsJointRate=np.sqrt(np.mean(x[seg,137:181]**2)),rmsDelta=np.sqrt(np.mean(np.diff(r['ctrl'],axis=0)**2)))
    # Final full second plus separate 1s extension. Inspect all speed samples, not only the last tick.
    stopped=False
    if full:
        final=np.linalg.norm(x[-1,131:134]);jrate=abs(x[-1,137:181]).max()
        peaks=speed[-400:].reshape(8,50).max(1)
        tailLoads=loads[-400:].min((1,2));mainSpeed=peaks[:4].max();extSpeed=peaks[4:].max()
        badtime=np.flatnonzero((speed[stop:]>.05)|(loads[stop:].min((1,2))<35))
        delay=(badtime[-1]+1)*.005 if badtime.size else 0.
        stopg=dict(root=final<=.05,joint=jrate<=.50,tilt=pelvic[-1]<=10,both35=tailLoads[-100:].min()>=35,
                mainSpeed=mainSpeed<=.05,tail95=(tailLoads[:200]>=30).mean()>=.95,
                extSpeed=extSpeed<=.05,nonrise=peaks[-1]<=peaks[4],response=delay<=2.3)
        stopped=all(stopg.values())
        meta.update(stopGates=stopg,stopDelay=delay,peakStop=mainSpeed,peakExt=extSpeed,tailPeaks=peaks,
            tailLoad=tailLoads.min(),heldTilt=pelvic[-1],rootRate=final,jointRate=jrate,
            stopTravel=norm(path[-1]-path[stop-1]),finalLoad=loads[-200:].mean((0,1)),holdDrift=norm(path[-200:]-path[-200]).max())
    meta['stopped']=stopped
    return meta

def line(m):
    keys=('duration','nSteps','nPass','net','minClear','maxSlip','stanceSlip','minAdvance','minProg','maxPlace','lowFrac','vRMSE','maxSteadyError','yawRMSE','yawPeak','endYawErr','errorEnd','contra','stopDelay','peakExt')
    print(' '.join('%s=%s'%(k,round(float(m[k]),4)) for k in keys if k in m and m[k] is not None),m['stopped'],m['firstBadStep'])
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]:
        with np.load(f) as r:
            m=score(r);print(f);line(m)
            print('safety',m['safety'],'agree',m['agreement'],m['phaseComplete'],'bad steps',[(q['index'],[k for k,v in q['gates'].items() if not v]) for q in m['steps'] if not q['passed']])
