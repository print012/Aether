"""Numeric external commands. No foot targets, end time or future fields are sent to the policy.
The main scripts are generated once at freeze with disjoint deterministic course namespaces.
"""
from common import *
def course(kind,idx,variant=1,domain='Tune'):
    assert variant in (-1,1)
    seed=int.from_bytes(hashlib.sha256(f'AW-30d-1|{domain}|{kind}|{idx}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    f=rng.uniform
    seq=[];events=[];n=0
    def hold(tag,t,v,w=0.,ramp=False):
        nonlocal n
        size=int(round(t*50));target=np.array([v,w*variant],float)
        start=seq[-1][-1] if seq else np.zeros(2)
        s=np.linspace(0,1,size+1)[1:,None]
        weight=(s*s*(3-2*s)) if ramp else np.ones_like(s)
        seq.append(start+(target-start)*weight)
        events.append(dict(tag=tag,start=n,end=n+size,speed=v,rate=w*variant,ramp=ramp));n+=size
    def pair(t,v,w,coast,tag):
        hold(tag+'a',t,v,w)
        hold(tag+'b',coast,v)
        hold(tag+'c',2*round(t*50)/50,v,-w)
        hold(tag+'d',coast,v)
        hold(tag+'e',t,v,w)
    # All inputs positive yaw -> left. Hallway sides are +/-2 m. S turns cancel ideal lateral travel analytically.
    h0=f(2.25,2.84);h1=f(5.15,6.05)
    if kind=='twenty':
        hold('rest',2.4,0)
        # With T=36 ticks at .205 m/s, stop after 19 advances, then one collecting step.
        hold('cruise',(15+19*36)/50,.205)
        hold('stop',5.5,0)
    elif kind=='duration':
        hold('rest',2.4,0);hold('start',3.1,.212);hold('accelerate',1.8,.356,ramp=True)
        hold('cruise',56.2,.356);hold('decelerate',1.8,.228,ramp=True)
        hold('slow',3.1,.228);hold('stop',5.6,0)
    elif kind in ('mixed','fast','limit','transfer'):
        # Every root pair has its own timings, speeds, and curvature.
        slow=f(.201,.235)
        high,turnV,turnW={
         'mixed':(f(.406,.476),f(.252,.345),f(.231,.332)),
         'fast':(f(.507,.570),f(.332,.392),f(.331,.415)),
         'limit':(f(.612,.695),f(.398,.505),f(.402,.562)),
         'transfer':(f(.369,.489),f(.242,.355),f(.246,.387))}[kind]
        hold('rest',h0,0);hold('start',f(2.67,3.52),slow)
        hold('accelerate',f(1.55,2.34),high,ramp=True)
        hold('cruise',f(3.22,4.49),high)
        hold('ease',f(1.15,1.85),turnV,ramp=True)
        hold('approach',f(1.53,2.22),turnV)
        turnT=min(.78/turnW,f(1.88,2.56))
        coast=f(.72,1.24)
        if kind=='transfer':
            # Novel paired pulse and reversed order; no key exactly matches the practice grid.
            pair(turnT,turnV,-turnW,coast,'weave')
            hold('straight',f(1.3,1.9),turnV)
            pair(f(1.25,1.82),turnV,turnW*.87,f(.4,.75),'return')
        else:pair(turnT,turnV,turnW,coast,'weave')
        hold('straighten',f(1.35,1.93),turnV)
        hold('decelerate',f(1.27,1.91),slow,ramp=True)
        hold('slow',f(2.41,3.69),slow)
        hold('stop',h1,0)
    elif kind=='endurance':
        slow=f(.207,.232)
        hold('rest',h0,0);hold('start',f(2.51,3.2),slow)
        for part in range(3):
            v=f(.31,.387);hi=f(.427,.512);sg=1-2*(part%2)
            hold(f'up{part}',f(1.6,2.21),hi,ramp=True)
            hold(f'cruise{part}',f(3.55,5.75),hi)
            hold(f'ease{part}',f(1.,1.5),v,ramp=True)
            hold(f'into{part}',f(1.2,1.82),v)
            pair(f(1.64,2.14),v,sg*f(.225,.337),f(.6,1.15),f'weave{part}')
            hold(f'out{part}',f(1.65,2.32),v)
        hold('down',1.9,slow,ramp=True);hold('slow',3.2,slow)
        hold('stop',h1+2.,0)
    elif kind=='restart':
        hold('rest',h0,0)
        for part in range(3):
            v=f(.282,.354)
            hold(f'go{part}',f(1.75,2.5),.216)
            hold(f'surge{part}',f(2.31,3.18),v)
            hold(f'corner{part}',f(1.45,2.02),v,(1-2*(part%2))*f(.19,.24))
            hold(f'break{part}',1.8,.221);hold(f'stop{part}',h1+.42*part,0)
    else:raise ValueError(kind)
    a=np.vstack(seq)
    assert np.isfinite(a).all()
    return a,events
def ids(k,group,i,side):
    # Vary first foot independently of the sign of the first turn.
    variant=(1-2*(i%2))*side
    c,e=course(k,i,variant,group)
    root=f'{group}{i:03d}'
    return dict(scenario=k,group=group,root=root,first=side,variant=variant,events=e,
        ticks=len(c),intentSHA=hashlib.sha256(c.tobytes()).hexdigest(),
        uid=f"{k}_{root}_{'L' if side>0 else 'R'}"),c
if __name__=='__main__':
    from metrics import travel
    for k in ['twenty','duration','mixed','fast','limit','transfer','endurance','restart']:
        a=[ids(k,'Tune',i,1)[1] for i in range(16)]
        print(k,'dev range times',min(map(len,a))*.02,max(map(len,a))*.02,'peak x',round(max(abs(travel(c)[2][:,0]).max() for c in a),3))
