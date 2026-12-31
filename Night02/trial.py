"""Audited deployment driver: accepted inputs are a single current command, body and clock state.
The only calls to mj_step are on the unique live state. The scoring scratch never reaches the policy.
"""
from common import *
from build import build
from deploy import Policy,ptr
import ctypes as ct
from courses import ids
from judge import assess,line
MODEL_SHA='b1f2f5224a444feceed75fd72d89c22049d318667788b1f8fd4874b9c391f144'
reader=ct.CDLL(str(build('measure')))
def model_sha(m):
    buf=np.zeros(mj.mj_sizeModel(m),dtype=np.uint8)
    mj.mj_saveModel(m,None,buf)
    return hashlib.sha256(buf).hexdigest()
def validate(r,e):
    x=r['raw'];u=x[:,181:225]
    assert x.shape[1]==272 and np.isfinite(x).all() and (x[:,19]==0).all()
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
def execute(env,weight,actor,spec,cmd,memory=None):
    assert model_sha(env.model)==MODEL_SHA
    assert hashlib.sha256(cmd.tobytes()).hexdigest()==spec['intentSHA']
    assert cmd.shape==(spec['ticks'],2) and cmd.dtype==np.float64 and np.isfinite(cmd).all()
    root=spec['root'];seed=groups[spec['group']][root]
    env.reset(dict(seed=seed))
    m,d=env.model,env.data
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any() and m.na==0 and not env.native.events
    before=d.qpos.copy()
    finger=hashlib.sha256(before.tobytes()).hexdigest()
    assert finger==json.loads((D/'docs/public_reset_sha.json').read_bytes())[spec['group']][root]
    assert d.time==0. and (d.qvel==0).all() and np.array_equal(env.native.idle_ctrl,d.ctrl)
    actor_model=Policy(env,weight,spec['first'],actor)
    actor_model.memory=memory
    assert not actor_model.shaped, 'experimental interpolation must have separate certification'
    interface='ramp' if actor_model.ramp else 'hold'
    scratch=mj.MjData(m)
    meas=(ct.c_void_p(m._address),ct.c_void_p(d._address),ct.c_void_p(scratch._address),
            m.site('skin_hand_l').id,m.site('skin_hand_r').id)
    n=len(cmd);samples=np.empty((4*n,272))
    obs=np.empty((n,*actor_model.obs.shape),'f');mu=np.empty((n,len(actor_model.action)),'f')
    target=np.empty((n,44));ctrl=np.empty((n,44));l2=np.empty((n,16));timing=np.zeros((n,2))
    terminal=-1
    start=time.perf_counter()
    for j,(speed,rate) in enumerate(cmd):
        old=d.ctrl.copy()
        tic=time.perf_counter_ns()
        u=actor_model(speed,rate)
        timing[j,0]=(time.perf_counter_ns()-tic)*1e-3
        if not (np.isfinite(u).all() and np.max(abs(u-old))<=.0500001 and (u>=env.lo-1e-7).all() and (u<=env.hi+1e-7).all()):
            raise RuntimeError(('interface',j))
        ctrl[j]=u;obs[j]=actor_model.obs;mu[j]=actor_model.action;target[j]=actor_model.target;l2[j]=actor_model.l2
        if interface=='hold':d.ctrl[:]=u
        for k in range(4):
            t=time.perf_counter_ns()
            if interface=='ramp':
                d.ctrl[:]=actor_model.applied(old,k)
                timing[j,0]+=(time.perf_counter_ns()-t)*1e-3
                t=time.perf_counter_ns()
            mj.mj_step(m,d)
            timing[j,1]+=(time.perf_counter_ns()-t)*1e-3
            ix=4*j+k;x=samples[ix]
            reader.measure(*meas,ptr(x))
            if x[19]!=0 or x[4] or x[5] or x[12] or x[13] or x[81]<.55 or x[57]<=.9063077870366499:
                terminal=ix;break
        if terminal>=0:break
    elapsed=time.perf_counter()-start
    result=dict(raw=samples[:ix+1],q0=before,obs=obs[:j+1],mu=mu[:j+1],target=target[:j+1],ctrl=ctrl[:j+1],l2=l2[:j+1],
        timingUs=timing[:j+1],wall=elapsed,command=cmd,seed=seed,root=root,first=spec['first'],terminal=terminal,actor=actor,
        modelSHA=MODEL_SHA,weightSHA=sha(weight),q0SHA=finger,interface=interface)
    alpha=np.full((j+1,1),actor_model.alpha[0])
    if actor_model.hasSpeedGain:
        f=np.clip((result['l2'][:,3:4]-.39)/.20,0.,1.);alpha+=.047*(f*f*(3-2*f))
    prev=np.vstack([env.native.idle_ctrl,result['ctrl'][:-1]])
    assert np.array_equal(result['ctrl'],exact_control(env,prev,prev+alpha*(result['target']-prev)))
    validate(result,env)
    if memory is not None:result['memory']=np.asarray(memory.hist)
    return result
def write_trial(out,env,weight,actor,spec,cmd,memory=None,geo=True):
    out=pathlib.Path(out)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'spec.json',spec)
    print('start',spec['uid'],flush=True)
    r=execute(env,weight,actor,spec,cmd,memory)
    with open(out/'real.npz','xb') as f:np.savez(f,**r)
    m=assess(r,spec,geo);m.update(archiveSHA=sha(out/'real.npz'),weightSHA=r['weightSHA'],modelSHA=r['modelSHA'],actor=actor,
        startSHA=r['q0SHA'],interface=r['interface'])
    line(m)
    dump(out/'score.json',m)
    return m
if __name__=='__main__':
    actor,weight,tag,k,idx,sign=sys.argv[1:]
    spec,cmd=ids(k,'Tune',int(idx),int(sign))
    write_trial(D/'runs'/tag,world(),D/weight,actor,spec,cmd)
