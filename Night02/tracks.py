"""Each command contains only the present speed and yaw rate. Positive yaw is anatomical left."""
from common import *
def make(group,i,first,scenario='passage',speed=1.13,delta=.012,hold=12.,rate=.134,second=1.845,rest=5.8,approach=.655,turnspeed=.425,exit=.64,ramp='cos',brake=.118,mid=0.,dwell=2.06,trim=0.,finish=.287,arc=0.,longturns=1,sporthold=7.6):
    assert first in (1,-1)
    root=f'{group}{i:03d}'
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'AN1|{group}|{i}|{scenario}|intent'.encode()).digest()[:7],'little'))
    f=rng.uniform;sign=first*(1-2*(i%2));chunks=[];events=[]
    def add(tag,sec,v,w=0.,shape=None):
        n=round(sec*50);a=sum(map(len,chunks))
        assert n>=1
        x=np.tile([float(v),float(w)],(n,1))
        if shape:
            q=np.linspace(0.,1.,n+1)[1:,None]
            if shape=='cos':q=.5-.5*np.cos(np.pi*q)
            if shape=='ease':q=q*q*(3.-2.*q)
            if shape=='trapezoid':
                q=np.where(q<=.15,.5*q*q/.15,np.where(q>=.85,.85-.5*(1-q)**2/.15,q-.075))/.85
            x=chunks[-1][-1]*(1-q)+x*q
        chunks.append(x);events.append(dict(tag=tag,start=a,end=a+n,speed=float(v),rate=float(w),ramp=bool(shape)))
    def rise(tag,v,rate,minimum=1.8):
        mult=1. if ramp=='linear' else 1.14 if ramp=='trapezoid' else 1.36
        add(tag,max(minimum,abs(chunks[-1][-1,0]-v)*mult/(rate*f(.93,1.07))),v,shape=ramp)
    slow=f(.211,.229);high=f(speed-delta,speed+delta)
    add('rest',f(2.28,2.75),0.)
    if scenario=='stepInput':
        add('cruise',hold+f(0,1.5),high)
    else:
        add('start',f(2.92,3.43),slow)
        add('launch',f(2.60,3.18),approach,shape='ease');add('approach',f(1.36,1.76),approach)
        if mid>0:
            rise('midIn',mid,rate);add('paceIn',dwell+f(-.16,.16),mid)
        if trim>0:
            rise('midFast',trim,rate);add('paceFast',dwell+f(-.16,.16),trim)
        rise('accelerate',high,rate)
        add('cruise',hold+f(0,1.5),high)
        if scenario in ['sport','joint']:
            peak=f(second-delta,second+delta)
            rise('toRun',peak,rate);add('race',sporthold+f(-.4,.54),peak)
            rise('toWalk',high,brake);add('walkAgain',f(2.2,2.6),high)
        if scenario not in ['snap']:
            if trim>0:
                rise('leaveFast',trim,brake);add('slowFast',dwell+f(-.16,.16),trim)
            if mid>0:
                rise('midOut',mid,brake);add('paceOut',dwell+f(-.16,.16),mid)
            if arc:
                add('ease',max(1.95,abs(chunks[-1][-1,0]-exit)/brake)*f(.96,1.04),exit,sign*arc,shape='ease')
                add('blendOut',.84,exit,shape='ease')
            else:rise('ease',exit,brake)
            add('return',f(1.64,2.18),exit)
            if scenario in ['course','joint','classic']:
                turn=turnspeed+f(-.018,.018);w=f(.285,.349)
                add('bendEntry',f(2.,2.42),turn,shape='ease');add('straight',1.8,turn)
                interval=round(f(1.68,1.97)*50)/50
                for j,g in enumerate([1,-2,1]):
                    add('curve'+str(j),abs(g)*interval,turn,sign*w*(1-2*(g<0)));add('straight',.75,turn)
                add('decelerate',2.2,slow,shape='ease');add('slow',2.37,slow)
                for direction in ([sign,-sign] if scenario=='classic' else [sign,-sign]*int(longturns/2)+[sign]*(longturns%2)):
                    sec=round(f(7.99,9.16)*50)/50;u=f(.213,.231)
                    for k in range(2):
                        add('halfTurn',sec,u,direction*np.pi/sec);add('extend',f(4.26,5.42),u)
                add('sprintExit',f(2.71,3.05),exit,shape='ease');add('finish',f(3.65,4.2),exit)
            elif scenario not in ['brake']:
                add('collect',f(2.62,3.12),finish,shape='ease');add('slow',f(1.89,2.39),finish)
    add('stop',rest,0.)
    cmd=np.vstack(chunks)
    assert np.isfinite(cmd).all() and cmd.dtype==np.float64
    return dict(group=group,root=root,uid=scenario+'_'+root+('_L' if first>0 else '_R'),scenario=scenario,first=first,events=events,ticks=len(cmd),intentSHA=hashlib.sha256(cmd.tobytes()).hexdigest()),cmd
def check(d):
    from metrics import travel
    out=[]
    for i in range(16):
        s,c=make('Tune',i,1,**d)
        path=travel(c)[2];out.append([np.abs(path[:,0]).max(),path[:,1].max(),path[:,1].min(),len(c)*.02])
    print(d,np.round(np.max(out,0),2))
if __name__=='__main__':
    for opts in [dict(scenario='passage'),dict(scenario='course'),dict(scenario='sport',hold=6.,rate=.2,brake=.19),dict(scenario='joint',hold=6.,rate=.2,brake=.19)]:check(opts)
