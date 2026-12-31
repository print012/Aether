"""Public AetherWalk L3 API. One call per 20 ms control tick with the latest command.

This file and the exported actor module can execute without Torch or the training plug-in.
No environment step, future commands, id/seed, observation history file, reference motion or teacher is passed.
"""
from common import *
import ctypes as ct
from build import build
def ptr(v):return ct.c_void_p(v.ctypes.data)
def box(e):return np.stack([e.native.idle_ctrl,e.lo,e.hi,e.native.ctrl_low,e.native.ctrl_high])
class Policy:
    def __init__(self,e,weight,first=1,actor='actorD'):
        self.e=e
        self.actor=actor
        self.lib=ct.CDLL(str(build(actor)))
        state,o,_,_,_,a,_,nw,_,_=[self.lib.size(i) for i in range(10)]
        self.state=np.zeros(state,dtype=np.uint8)
        self.limits=box(e)
        with np.load(weight,allow_pickle=False) as f:
            self.w=f['w'].copy()
            self.alpha=np.array(f['P'],dtype=np.float64)
        self.ramp=hasattr(self.lib,'subcontrol')
        self.shaped=hasattr(self.lib,'proportional')
        self.hasSpeedGain='.047*smooth((p.sv-.39)/.20)' in (D/(actor+'.c')).read_text(encoding='utf8')
        self.memory=None
        assert self.w.shape==(nw,) and self.w.dtype==np.float32 and self.w.flags.c_contiguous and 0<self.alpha[0]<=1
        self.obs=np.empty((2,o),'f')
        self.action=np.empty(a,'f')
        self.ctrl=np.empty(44)
        self.target=np.empty(44)
        self.l2=np.empty(16)
        self.intent=np.zeros(2,dtype=np.float64)
        self.args=(ct.c_void_p(e.model._address),ct.c_void_p(e.data._address),
            *[ptr(x) for x in (self.state,self.limits,self.alpha,self.w,self.intent,self.obs,self.action,self.target,self.ctrl,self.l2)])
        assert first in [-1,1]
        self.lib.clock_init(ptr(self.state),int(first))
    def __call__(self,speed,yaw_rate):
        """Return the final 44 position-servo commands. Ready for data.ctrl[:] assignment.
        Positive angular velocity turns from +Z to +X (anatomical left), speed in m/s, yaw in rad/s.
        """
        self.intent[0]=speed;self.intent[1]=yaw_rate
        if self.memory is not None:
            delta=self.memory.apply(self.intent)
            self.lib.heading_increment(ptr(self.state),ct.c_double(delta))
        self.lib.actone(*self.args)
        return self.ctrl.copy()
    def applied(self,previous,k):
        if self.ramp:
            out=np.empty(44)
            self.lib.subcontrol(ptr(self.limits),ptr(previous),ptr(self.ctrl),k,ptr(out))
            return out
        if self.shaped:
            out=np.empty(44)
            self.lib.proportional(ptr(self.limits),ptr(previous),ptr(self.ctrl),k,ptr(out),ct.c_double(self.alpha[1]))
            return out
        return self.ctrl
    def valid_goal(self,old):
        alpha=self.alpha[0]
        if self.hasSpeedGain:
            f=np.clip((self.l2[3]-.39)/.20,0.,1.)
            alpha+=.047*(f*f*(3-2*f))
        return exact_control(self.e,old,old+alpha*(self.target-old))

def preview(file,actor,source):
    e=world()
    with np.load(source,allow_pickle=False) as f:
        root=str(f['root']);seed=groups[root[:-3]][root]
        e.reset(dict(seed=seed))
        model=Policy(e,file,int(f['first']),actor)
        assert np.array_equal(f['q0'],e.data.qpos)
        cmd=f['command'];raw=f['raw'];running=[];controls=f['ctrl']
        for j,(v,w) in enumerate(cmd[:len(controls)]):
            a=time.perf_counter_ns()
            u=model(v,w)
            running.append((time.perf_counter_ns()-a)*1e-3)
            if not np.array_equal(u,controls[j]):raise RuntimeError(('action',j,np.max(abs(u-controls[j]))))
            old=e.data.ctrl.copy()
            for ix in range(j*4,min(j*4+4,len(raw))):
                e.data.ctrl[:]=model.applied(old,ix-j*4)
                mj.mj_step(e.model,e.data)
                if not (np.array_equal(e.data.qpos,raw[ix,80:131]) and np.array_equal(e.data.qvel,raw[ix,131:181])):
                    raise RuntimeError(('state',ix))
        print('IDENTICAL',len(controls),'ticks',len(raw),'5ms samples, inference us mean/p95/max',np.round([np.mean(running),np.quantile(running,.95),max(running)],3))
if __name__=='__main__':preview(*sys.argv[1:])
