"""Dynamic certification and diagnostics. Takes only the post-run archive and command metadata.
No reference to network class, origin, weights, or seed-specific exception."""
from common import *
from metrics import score,travel,wrap,dot,norm,unit,longest,spans
def assess(r,spec,expertGeom=False):
    m=score(r,brief=False)
    x=r['raw'];cmd=r['command'];n=len(x)
    goal,alpha,target=travel(cmd);goal=goal[:n];alpha=alpha[:n];target=target[:n]
    fwd=dot(x[:,23:26:2],unit(alpha))
    yaw=np.arctan2(x[:,55],x[:,61]); headingError=np.degrees(wrap(yaw-alpha))
    assert hashlib.sha256(cmd.tobytes()).hexdigest()==spec['intentSHA']
    assert m['root']==spec['root'] and m['first']==('L' if spec['first']>0 else 'R')
    assert r['seed']==groups[spec['group']][spec['root']]
    on=int(4*np.flatnonzero(cmd[:,0]>.02)[0]);off=int(4*(np.flatnonzero(cmd[:,0]>.02)[-1]+1))
    L=len(m['steps']);slots=[];steady=[];turns=[];phases=[]
    del m['segments']
    for active in spec['events']:
        a=4*active['start'];b=min(n,4*active['end'])
        if b<=a:continue
        v=active['speed'];g=active['rate'];sl=slice(a,b)
        h0=max(0,a-1)
        ideal=np.degrees(alpha[b-1]-alpha[h0]);dyaw=np.degrees(np.unwrap(yaw[h0:b])[-1]-yaw[h0])
        slot=dict(**active,actualEnd=b*.005,vAvg=fwd[sl].mean(),vTargetAvg=goal[sl,0].mean(),vMax=fwd[sl].max(),
            vMin=fwd[sl].min(),expectedTurn=ideal,actualTurn=dyaw,yawErrEnd=headingError[b-1],
            targetYawEnd=np.degrees(alpha[b-1]),actualYawEnd=np.degrees(yaw[b-1]))
        if v>.02 and not active['ramp'] and (b-a)>=220:
            late=slice(max(a+100,b-min(250,int(.5*(b-a)))),b)
            slot.update(lateVel=fwd[late].mean(),lateError=fwd[late].mean()-v)
            steady.append(abs(slot['lateError']))
        if abs(ideal)>=10:
            turns.append(dyaw/ideal);slot['ratio']=dyaw/ideal
        if active['ramp'] and b-a>=200:
            dv=v-cmd[active['start']-1,0]
            if abs(dv)>=.06:
                # Compare averages before ramp and 0.55..1.05 s after (no shift applied to vRMSE).
                after=fwd[b+110:b+210]
                if len(after):
                    change=after.mean()-fwd[a-100:a].mean()
                    slot.update(deltaTarget=dv,deltaActual=change,responseRatio=change/dv)
                    phases.append(change/dv)
        slots.append(slot)
    m['segments']=slots
    m['steadyErrMax']=max(steady,default=None)
    m['turnGainMin']=min(turns,default=None)
    m['rampGainMin']=min(phases,default=None)
    m['targetLength']=cmd[:,0].sum()*.02
    m['maxStepSlip']=max(m['rawSlipAll'])
    m['minBodyProgress']=min([a['progPelvis'] for a in m['steps'][1:-1]],default=None)
    m['max5msCtrlDiff']=np.max(np.abs(np.diff(x[:,181:225],axis=0)),initial=0.)
    m['max20msCtrlDiff']=np.max(np.abs(x[4:,181:225]-x[:-4,181:225]),initial=0.)
    m['meanSagittalVel']=fwd[on:off].mean() if n>on else None
    m['maxAcceleration200ms']=np.max(abs((fwd[40:]-fwd[:-40])/.2),initial=0.)
    m['peakYawRate200ms']=np.max(abs(np.degrees(wrap(yaw[40:]-yaw[:-40])/.2)),initial=0.)
    if n>off+400:
        loads=np.stack([x[:,:2],x[:,8:10]],axis=1)
        frac=loads[:,:,0]/np.maximum(1,loads.sum(2))
        m['startFraction']=frac[on-20:on].mean(0)
        m['endFraction']=frac[-200:].mean(0)
        m['loadDiffPP']=np.max(abs(m['endFraction']-m['startFraction']))*100
        m['balanceNearStart']=m['loadDiffPP']<=2.5
        # The commanded stop is observed without terminating the run or changing the input.
        m['settledBilateral']=bool(np.min(loads[-400:])>=30)
        m['riseAfterStop']=float(m['tailPeaks'][-1]-m['tailPeaks'][4])
        m['stopSpeed2s']=float(max(m['peakStop'],m['peakExt']))
    if L:
        limits=[(m['steps'][j]['off'],m['steps'][j]['side']) for j in range(L)]
        m['meanStepInterval']=float(np.mean(np.diff([a for a,b in limits]))*.005) if L>1 else None
        m['maxStepInterval']=max((limits[i+1][0]-limits[i][0] for i in range(L-1)),default=0)*.005
        m['stepErrorFirst']=next((s['off']*.005 for s in m['steps'] if not s['passed']),None)
    if expertGeom:
        from clearance import geometry
        m['geometry']=geometry(r)
    # Count matched, single, physically raised unload intervals before each new opposite support.
    gates=dict(safety=all(m['safety'].values()) and m['max20msCtrlDiff']<=.0500001 and m['max5msCtrlDiff']<=.0500001,
        quiet=m['quiet'],unloadAgreement=m['agreement'],clockAndPhysicalSteps=m['phaseComplete'],
        allSteps=L>0 and m['nPass']==L,slip=m['maxStepSlip']<.25,
        length=L==20 if spec['scenario']=='twenty' else L>=100 if spec['scenario'] in ['duration','endurance'] else L>=20,
        progress=L>2 and m['minBodyProgress']>=.12 and m['advPath']>=.12*L,
        continuous=L>2 and m['lowFrac']<=.02 and m['maxLow']<=.20 and m['maxStepInterval']<=1.,
        swing=L>2 and m['contra']>=.90 and m['bilatBack']<=.05 and m['armFootCorr'] is not None and m['armFootCorr']<=-.60,
        response=L>0 and 0<m['firstOffDelay']<=1.0 and (not phases or min(phases)>=.55),
        speed=m.get('vRMSE',99)<=.060 and bool(steady) and max(steady)<=.040,
        heading=m.get('yawRMSE',99)<=5 and m.get('yawPeak',99)<=12 and abs(m['endYawErr'])<=3 and (not turns or min(turns)>=.70),
        position=m['errorEnd']<=.18+.012*m['targetLength'],
        stop=m['stopped'] and m.get('settledBilateral',False))
    if str(r.get('interface','hold'))=='ramp':gates['rate5ms']=m['max5msCtrlDiff']<=.0125001
    m.update(scenario=spec['scenario'],uid=spec['uid'],gates=gates,passed=all(gates.values()),
        failed=[k for k,v in gates.items() if not v],intentSHA=spec['intentSHA'])
    return m
def line(m):
    val=lambda k:float(m.get(k) or 0.)
    print('%s %s %d/%d Znet%.3f slip%.3f lift%.1fmm yaw%.2f end%.3f rms%.3f stop%.4f'%(m['uid'],','.join(m['failed']) or 'PASS',m['nPass'],m['nSteps'],m['net'],m['maxStepSlip'],1e3*val('minClear'),val('yawRMSE'),m['errorEnd'],val('vRMSE'),val('peakExt')),flush=True)
