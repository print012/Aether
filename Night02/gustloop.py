"""Pure L3 execution with a 20ms command and a neural rate residual at 5ms after entering fast locomotion."""
from common import *
from deploy import ptr,box
from trial import reader,model_sha,MODEL_SHA,validate
from build import build
from clearance import gaps
from diagnose import compute
from tracks import make as course
import ctypes as ct
def make(group,i,first,scenario,**opts):
    if scenario!='airborne':return course(group,i,first,scenario,**opts)
    speed=opts['speed'];delta=opts['delta'];timeHigh=opts['hold']
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'AirRound1 public|{group}|{i}'.encode()).digest()[:7],'little'))
    f=rng.uniform;v=f(speed-delta,speed+delta);root=f'{group}{i:03d}'
    sections=[];events=[]
    def add(tag,t,v,ramp=False):
        n=round(t*50);a=sum(len(x) for x in sections)
        if ramp:y=np.linspace(sections[-1][-1,0],float(v),n+1)[1:]
        else:y=np.full(n,float(v))
        sections.append(np.stack([y,0.*y],axis=1))
        events.append(dict(tag=tag,start=a,end=a+n,speed=v,rate=0.,ramp=ramp))
    add('rest',f(2.15,2.75),0.);add('start',f(2.32,2.68),.228)
    add('launch',f(3.13,3.62),.576,True);add('approach',f(1.28,1.75),.576)
    add('accelerate',f(5.05,6.19)*(v-.576),v,True);add('race',timeHigh,v)
    add('toWalk',f(5.12,6.28)*(v-.576),.576,True);add('walkAgain',2.68,.576)
    add('collect',2.67,.286,True);add('slow',1.78,.286);add('stop',6.,0.)
    c=np.vstack(sections)
    return dict(group=group,root=root,uid=scenario+'_'+root+('_L' if first>0 else '_R'),scenario=scenario,first=first,events=events,ticks=len(c),intentSHA=hashlib.sha256(c.tobytes()).hexdigest()),c
class FastPolicy:
    def __init__(self,e,weight,first,actor):
        self.lib=ct.CDLL(str(build(actor)));self.e=e
        size,n,_,_,_,na,_,nw,_,_=map(self.lib.msize,range(10))
        self.state=np.zeros(size,'u1');self.b=box(e)
        with np.load(weight,allow_pickle=False) as f:self.w=f['w'].copy();self.p=f['P'].copy()
        assert self.w.size==nw and self.w.dtype==np.float32 and self.w.flags.c_contiguous and self.p.dtype==np.float64
        self.obs=np.zeros((2,n),'f');self.mu=np.zeros(na,'f');self.intent=np.zeros(2);self.u=np.zeros(44);self.l2=np.zeros(16)
        assert n in (128,160) and na==17 and len(self.p)>=23
        self.args=(ct.c_void_p(e.model._address),ct.c_void_p(e.data._address),*[ptr(x) for x in (self.state,self.b,self.p,self.w,self.intent,self.obs,self.mu,self.u,self.l2)])
        self.lib.start_micro(ptr(self.state),int(first))
        self.gate=self.p[42] if 'st->velocity>P[42]' in (D/(actor+'.c')).read_text(encoding='utf8') else 1.55
        self.fine=False
    def run(self,v,w):
        self.intent[0]=v;self.intent[1]=w
        self.lib.fast_decide(*self.args)
        if hasattr(self.lib,'isfast'):self.fine=bool(self.lib.isfast(ptr(self.state)))
        else:self.fine|=bool(.5*(self.l2[12]+self.l2[13])>self.gate)
        return self.u
reader=ct.CDLL(str(build('loadmeter')))
def validate(r,e,pulse):
    x=r['raw'];u=x[:,181:225]
    assert x.shape[1]==272 and np.isfinite(x).all() and np.array_equal(x[:,19],np.max(abs(.70*pulse[:len(x)]),axis=1))
    assert np.max(abs(x[:,18]-.005*np.arange(1,len(x)+1)))<1e-8
    assert np.min(u-e.lo)>-1e-7 and np.max(u-e.hi)<1e-7
    prev=np.vstack([e.native.idle_ctrl,r['ctrl'][:-1]])
    assert abs(r['ctrl']-prev).max()<=.0500001
    for k in range(4):
        cmd=u[k::4];n=len(cmd)
        if r['interface']=='hold' or k==3:assert np.array_equal(cmd,r['ctrl'][:n])
        elif r['interface']=='ramp':
            val=prev+((k+1)*.25)*(r['ctrl']-prev)
            assert np.array_equal(cmd,exact_control(e,prev,val)[:n])
    assert np.max(abs(u[4:]-u[:-4]),initial=0)<=.0500001
    if r['interface']=='ramp':assert abs(np.diff(np.vstack([e.native.idle_ctrl,u]),axis=0)).max()<=.0125001
    assert e.model.actuator_forcelimited.all()
    assert (x[:,225:269]>=e.model.actuator_forcerange[:,0]-1e-8).all() and (x[:,225:269]<=e.model.actuator_forcerange[:,1]+1e-8).all()
    assert not e.data.warning.number.any()
def execute(e,wp,actor,s,cmd,pulse):
    assert model_sha(e.model)==MODEL_SHA and hashlib.sha256(cmd.tobytes()).hexdigest()==s['intentSHA']
    assert cmd.shape==(s["ticks"],2) and cmd.dtype==np.float64 and np.isfinite(cmd).all()
    seed=groups[s['group']][s['root']]
    e.reset(dict(seed=seed));q=e.data.qpos.copy();d=e.data;m=e.model
    finger=hashlib.sha256(q.tobytes()).hexdigest()
    assert finger==reset_fingerprint(s['group'],s['root'])
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
    assert d.time==0 and not d.qvel.any() and np.array_equal(d.ctrl,e.native.idle_ctrl) and not e.native.events and not m.na
    net=FastPolicy(e,wp,s['first'],actor)
    scratch=mj.MjData(m);meas=(ct.c_void_p(m._address),ct.c_void_p(d._address),ct.c_void_p(scratch._address),m.site('skin_hand_l').id,m.site('skin_hand_r').id)
    n=len(cmd);x=np.empty((4*n,272));u=np.empty((n,44));l=np.empty((n,16));obs=np.empty((4*n,*net.obs.shape),'f');y=np.empty((4*n,len(net.mu)),'f')
    fine=np.zeros(4*n,bool);tim=np.zeros((n,2));start=time.perf_counter();bad=-1
    for j,(v,w) in enumerate(cmd):
        for k in range(4):
            t=j*4+k;tic=time.perf_counter_ns();eff=net.run(v,w);tim[j,0]+=(time.perf_counter_ns()-tic)*1.e-3
            assert np.isfinite(eff).all() and abs(d.ctrl-eff).max()<=(.0125001 if net.fine else .0500001)
            if not k:l[j]=net.l2
            else:assert np.array_equal(l[j],net.l2)
            if k and not net.fine:assert np.array_equal(eff,d.ctrl)
            obs[t]=net.obs;y[t]=net.mu;u[j]=eff;d.ctrl[:]=eff;fine[t]=net.fine
            d.xfrc_applied[1,:3]=pulse[t]*.30;d.xfrc_applied[3,:3]=pulse[t]*.70
            a=time.perf_counter_ns();mj.mj_step(m,d);tim[j,1]+=(time.perf_counter_ns()-a)*1.e-3
            z=x[t];reader.measure(*meas,ptr(z))
            if z[4] or z[5] or z[12] or z[13] or z[81]<.55 or min(z[57],z[66])<=.9063077870366499:
                bad=t;break
        if bad>=0:break
    r=dict(seed=seed,root=s['root'],first=s['first'],actor=actor,q0=q,q0SHA=finger,command=cmd,raw=x[:t+1],ctrl=u[:j+1],l2=l[:j+1],obs=obs[:t+1],mu=y[:t+1],fine=fine[:t+1],
        interface='holdThen200',timingUs=tim[:j+1],terminal=bad,wall=time.perf_counter()-start,modelSHA=MODEL_SHA,weightSHA=sha(wp))
    r["pulse"]=pulse;validate(r,e,pulse)
    return r
def repeat_nn(e,actor,wp,r,cmd,pulse):
    e.reset(dict(seed=r['seed']));m=e.model;d=e.data;net=FastPolicy(e,wp,r['first'],actor)
    assert np.array_equal(r['q0'],d.qpos) and np.array_equal(r['command'],cmd)
    assert model_sha(m)==MODEL_SHA==r['modelSHA']
    for t,row in enumerate(r['raw']):
        u=net.run(*cmd[t//4])
        assert np.array_equal(row[181:225],u) and np.array_equal(net.l2,r['l2'][t//4])
        assert np.array_equal(net.mu,r['mu'][t]) and np.array_equal(net.obs,r['obs'][t]) and net.fine==r['fine'][t]
        assert np.max(abs(u-d.ctrl))<=(.0125001 if net.fine else .0500001)
        if not net.fine and t%4:assert np.array_equal(u,d.ctrl)
        d.ctrl[:]=u
        d.xfrc_applied[1,:3]=pulse[t]*.3;d.xfrc_applied[3,:3]=pulse[t]*.7
        mj.mj_step(m,d)
        assert d.time==row[18] and np.array_equal(d.qpos,row[80:131]) and np.array_equal(d.qvel,row[131:181])
    assert len(r["raw"])<=4*len(cmd) and not d.warning.number.any() and sha(wp)==r["weightSHA"]
    return (len(r['raw'])+3)//4
