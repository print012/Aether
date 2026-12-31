"""External intents only. The actor has no file, task, waypoint, seed or future command input."""
from common import *
from tracks import make
from metrics import travel
WIND=json.loads((D/'release.json').read_bytes())['Wind']
DELICATE=json.loads((D/'release.json').read_bytes())['Delicate']
def steer(s,c,rate,cycles=1):
    c=c.copy();ev=next(e for e in s['events'] if e['tag']=='race')
    a=ev['start']+25;b=ev['end']-68
    tau=(np.arange(b-a)+.5)/(b-a)
    w=rate*(np.cos(2*np.pi*tau*cycles)-np.cos(4*np.pi*tau*cycles))*.69
    c[a:b,1]=w
    return {**s,'steering':dict(peak=float(np.abs(w).max()),rate=rate,cycles=cycles),'intentSHA':hashlib.sha256(c.tobytes()).hexdigest()},c
def rng(group,i,kind):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'Aether2 varied intent | {group} | {kind} | {i}'.encode()).digest()[:7],'little'))
def new(s,lst):
    ev=[];chunks=[];start=0
    for tag,v,ramp in lst:
        if not len(v):continue
        events=dict(tag=tag,speed=v[-1,0],rate=v[-1,1],start=start,end=start+len(v),ramp=bool(ramp))
        ev.append(events);chunks.append(v);start+=len(v)
    c=np.ascontiguousarray(np.vstack(chunks),dtype='d')
    return {**s,'events':ev,'ticks':len(c),'intentSHA':hashlib.sha256(c.tobytes()).hexdigest()},c
def runway(s,c,limit=57.6):
    # Shorten the last forward extension before sprintExit, then finish, to reserve space ahead of the wall.
    # Does not alter runway, acceleration, braking, cruise, race, turns, or post-stop observation.
    y=travel(c)[2]
    delta=max(0.,y[-1,1]-limit)
    if not delta:return s,c
    chunks=[[p['tag'],c[p['start']:p['end']],p['ramp']]for p in s['events']]
    for tag in ('extend','finish'):
        idx=max(i for i,(name,_,_) in enumerate(chunks)if name==tag)
        u=chunks[idx][1]
        cut=min(max(0,len(u)-65),max(0,int(np.ceil(delta/u[-1,0]*50))))
        if cut:chunks[idx][1]=u[:-cut];delta-=cut*u[-1,0]*.02
    if delta>0:
        idx=next(i for i,(name,_,_) in enumerate(chunks) if name=='extend')
        u=chunks[idx][1]
        chunks[idx][1]=np.vstack([u,np.tile(u[-1],(int(np.ceil(delta/u[-1,0]*50)),1))])
    info,cmd=new(s,chunks)
    return {**info,'nominalEndBefore':float(y[-1,1]),'limit':limit,'nominalEndAfter':float(travel(cmd)[2][-1,1])},cmd
def raceplus(s,c):
    p=next(a for a in s['events'] if a['tag']=='toWalk')
    high=c[p['start']-1,0];walk=c[p['end']-1,0]
    pieces=[]
    for r in s['events']:
        if r['tag']!='toWalk':pieces.append((r['tag'],c[r['start']:r['end']],r['ramp']));continue
        co=np.full((68,2),[2.052,0.])
        co[:15,0]=np.linspace(high,2.052,16)[1:]
        part=np.zeros((round((2.052-walk)/.222*50),2))
        part[:,0]=np.linspace(2.052,walk,len(part)+1)[1:]
        pieces.extend([('coast',co,True),('toWalk',part,True)])
    return new(s,pieces)
def mission(kind,group,i,side):
    if kind=="Double":
        from interval_policy import double
        return double(group,i,side)
    if kind in ('Main','Dash','Walk','Delicate'):
        opt=dict(Main=WIND['joint'],Dash=WIND['dash'],Walk=WIND['course'],Delicate=DELICATE['course'])[kind]
        return make(group,i,side,**opt)
    g=rng(group,i,kind);r=g.uniform
    opt=WIND['joint'].copy()
    if kind=='Range':
        opt.update(second=1.804+(.244*(i+r(.08,.92))/16.),rate=r(.209,.24),brake=r(.202,.234),hold=r(6.05,6.46),sporthold=r(6.56,7.18),dwell=r(1.33,1.65))
    elif kind=='Span':
        opt.update(turnspeed=.307)
    elif kind=='Top':
        opt.update(second=2.043,rate=.228,brake=.222,sporthold=6.55)
    elif kind=='Surge':
        opt.update(second=2.110,rate=.226,brake=.222,sporthold=6.49,turnspeed=.301)
    elif kind=='Curve':
        opt.update(sporthold=r(6.89,7.34))
    else:raise ValueError(kind)
    s,c=make(group,i,side,**opt)
    if kind=='Surge':
        # The higher speed and intermediate downshift need more space. Keep both plateaux >=6s
        # and complete both turns; increase the reverse extension before turning forward again.
        pieces=[]
        for ev in s['events']:
            tag=ev['tag'];u=c[ev['start']:ev['end']]
            if tag=='cruise':u=u[:round(r(6.08,6.23)*50)]
            if tag=='race':u=u[:round(r(6.09,6.31)*50)]
            if tag=='straight':u=u[:round(.54*50)]
            if tag=='slow':u=u[:68]
            pieces.append((tag,u,ev['ramp']))
        s,c=raceplus(*new(s,pieces))
    if kind=='Span':s,c=intermission(s,c,i,r)
    if kind=='Curve':s,c=steer(s,c,r(.16,.214)*side*(1-2*(i%2)))
    return runway(s,c)



def intermission(s,c,i,r):
    levels=[1.202,1.281,1.35,1.416,1.479,1.539,1.596,1.653,1.710,1.766]
    mid=levels[i%len(levels)]+r(-.008,.008)
    chunks=[]
    for ev in s['events']:
        tag=ev['tag'];v=c[ev['start']:ev['end']]
        if tag=='cruise':v=v[:round(r(6.10,6.36)*50)]
        if tag=='race':v=v[:round(r(6.13,6.43)*50)]
        if tag=='toRun':
            speed=c[ev['start']-1,0]
            for k,value,ramp in [('intermediateRise',mid,True),('intermediate',mid,False),('toRun',ev['speed'],True)]:
                n=round(50*(abs(value-speed)/r(.212,.231) if ramp else r(2.23,2.95)))
                u=np.full((n,2),[value,0.])
                if ramp:u[:,0]=np.linspace(speed,value,n+1)[1:]
                chunks.append((k,u,ramp));speed=value
            continue
        chunks.append((tag,v,ev['ramp']))
    return new(s,chunks)

