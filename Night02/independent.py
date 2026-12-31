"""Independent instrument check. Does not import the controller, evaluator, C measurement or verifier.
Only the public world constructor, seed, applied targets and (in the gust study) specified external pulse enter integration.
Nothing from the archived qpos, qvel, constraint solver state or contact forces is used to advance physics.
"""
from common import *
from pathlib import Path
import math,concurrent.futures as cf
def read(p):return json.loads(Path(p).read_bytes())
def intervals(mask):
    idx=np.where(mask)[0]
    if len(idx)==0:return []
    return [(int(x[0]),int(x[-1])+1) for x in np.split(idx,np.where(np.diff(idx)>1)[0]+1)]
def check_events(x,score):
    total=x[:,[0,1,8,9]]
    free=(np.max(total,1)<1)&(x[:,16]>.001)&(x[:,17]>.001)
    free[1:]&=(x[:-1,16]>.001)&(x[:-1,17]>.001)
    free[0]=False
    ranges=[(i,j) for i,j in intervals(free)if j>=i+4]
    assert len(ranges)==len(score['flights'])
    for (a,b),event in zip(ranges,score['flights']):
        assert (a,b)==(event['a'],event['b'])
        valid=False
        for t in range(b,min(b+30,len(x))):
            left=min(x[t,0],x[t,8])>=30;right=min(x[t,1],x[t,9])>=30
            if not(left or right):continue
            if left==right:break
            foot=0 if left else 1;other=1-foot;dur=0;peak=0.
            assert t==event['land'] and 'LR'[foot]==event['leg']
            for q in range(t,min(t+45,len(x))):
                f=min(x[q,foot],x[q,8+foot])
                if f<30 or max(x[q,other],x[q,8+other])>=5:break
                dur+=1;peak=max(peak,f)
            valid=(dur>=12 and peak>=200)
            break
        assert valid==bool(event['valid'])
    for q in score['measured']:
        if q['tag'] not in ('cruise','race','secondRace','intermediate'):continue
        lo,hi=q['a'],q['b'];items=[e for e in score['flights'] if lo<=e['a'] and e['b']<=hi and (e['land'] is None or e['land']<hi)]
        best=cnt=0;old=None
        for e in items:
            if not e['valid']:cnt=0;old=None;continue
            cnt=cnt+1 if old and old['leg']!=e['leg'] and 28<=e['land']-old['land']<=120 else 1
            old=e;best=max(best,cnt)
        assert best==q['alternating']
    if score['mixed']:
        for step in score['steps']:
            a=step['off'];b=step['land'];i=int(step['side']=='R')
            assert b-a>=4 and x[a:b,16+i].max()>=.030
            assert x[a:b,30+3*i].max()-x[max(0,a-15),30+3*i]>=.03
            assert np.max(total[a:b,i::2])<5
        assert np.min(total[-400:])>=30 and np.linalg.norm(x[-400:,23:26],axis=1).max()<=.05
    return len(ranges)
def one(loc):
    folder=Path(loc);begin=time.time()
    with np.load(folder/'real.npz',allow_pickle=False)as f:
        x=f['raw'];seed=int(f['seed']);q0=f['q0'];cmd=f['reference'] if 'reference'in f.files else f['command']
        model=str(f['modelSHA']);recorded=str(f['weightSHA'])
        pulse=f['pulse']if 'pulse'in f.files else None
    score=read(folder/'score.json');spec=read(folder/'spec.json')
    if spec['group']=='PaceCheck':assert seed==read(D/'frequency/reg.json')['seeds'][spec['root']]
    else:assert seed==groups[spec['group']][spec['root']]
    assert model=='b1f2f5224a444feceed75fd72d89c22049d318667788b1f8fd4874b9c391f144'
    e=world();m=e.model;e.reset(dict(seed=seed));d=e.data
    assert m.opt.timestep==.005 and m.opt.cone==1 and m.nv==50 and m.nu==44 and m.na==0
    assert np.array_equal(d.qpos,q0) and not d.qvel.any() and d.time==0
    tmp=mj.MjData(m)
    if pulse is None:assert not x[:,19].any()
    else:
        p=np.zeros_like(pulse);a=spec['begin']
        for j in range(16):p[a+j,0]=spec['first']*(1-2*(int(spec['root'][-3:])%2))*spec['meanN']*(1.-math.cos(math.tau*(j+.5)/16))
        assert np.allclose(p,pulse,rtol=1.e-13,atol=1.e-12)
    n=len(x);jac=np.empty((3,50));counts=[0,0];pre=0.;peak=0.;diff=0.;dLoad=0.
    states=np.empty((n,146));sole=np.empty((n,12));vel=np.empty((n,3))
    indexes=np.r_[20:26,28:34];typ=m.geom_type[indexes];size=m.geom_size[indexes];box=typ==mj.mjtGeom.mjGEOM_BOX
    assert np.all(box|(typ==mj.mjtGeom.mjGEOM_CAPSULE))
    vv=np.empty((n,12,3));yy=np.empty((n,12));tested=0
    for t,row in enumerate(x):
        d.ctrl[:]=row[181:225]
        if pulse is not None:
            d.xfrc_applied[1,:3]=pulse[t]*.3;d.xfrc_applied[3,:3]=pulse[t]*.7
            assert row[19]==np.max(abs(d.xfrc_applied));tmp.xfrc_applied[:]=d.xfrc_applied
        mj.mj_step(m,d)
        states[t,:51]=d.qpos;states[t,51:101]=d.qvel;states[t,101:145]=d.actuator_force;states[t,-1]=d.time
        tmp.qpos[:]=d.qpos;tmp.qvel[:]=d.qvel;tmp.ctrl[:]=d.ctrl;tmp.time=d.time;tmp.qacc_warmstart[:]=d.qacc_warmstart
        mj.mj_forward(m,tmp);mj.mj_subtreeVel(m,tmp)
        vel[t]=tmp.subtree_linvel[1]
        yy[t]=tmp.geom_xpos[indexes,1]-tmp.geom_xpos[0,1]
        vv[t]=tmp.geom_xmat[indexes,3:6]
        for clock,data in enumerate((d,tmp)):
            forces=[0.,0.];sl=[0.,0.]
            for contact in data.contact:
                a,b=contact.geom
                if a and b:continue
                body=m.geom_bodyid[a+b];side=0 if body in (16,17) else 1 if body in (20,21) else -1
                if side<0:continue
                address=contact.efc_address
                if address<0:continue
                # Elliptic cone normal is constraint row 0. No call to the main contact-force decoder.
                normal=max(0.,data.efc_force[address]);forces[side]+=normal
                if normal<5.:continue
                counts[clock]+=1
                # Pre-step (or recomputed) velocity from a rigid spatial twist, not the archived Jacobian.
                w=data.cvel[body];r=contact.pos-data.subtree_com[m.body_rootid[body]]
                vx=w[3]+w[1]*r[2]-w[2]*r[1];vz=w[5]+w[0]*r[1]-w[1]*r[0]
                tang=math.hypot(vx,vz)
                assert abs(abs(contact.frame[1])-1.)<1e-12
                if not clock:
                    pre=max(pre,tang)
                    mj.mj_jac(m,data,jac,None,contact.pos,int(body))
                    post=jac@data.qvel;tang=math.hypot(post[0],post[2])
                sl[side]=max(sl[side],tang)
            off=8*clock
            diff=max(diff,abs(sl[0]-row[off+2]),abs(sl[1]-row[off+3]))
            dLoad=max(dLoad,abs(forces[0]-row[off]),abs(forces[1]-row[off+1]))
            peak=max(peak,*sl)
    assert np.array_equal(states[:,:101],x[:,80:181]) and np.array_equal(states[:,101:145],x[:,225:269]) and np.array_equal(states[:,145],x[:,18])
    assert not d.warning.number.any() and np.array_equal(vel,x[:,23:26])
    for j in range(12):
        a=abs(vv[:,j])
        sole[:,j]=yy[:,j]-(np.einsum('ni,i->n',a,size[j]) if box[j] else size[j,0]+a[:,2]*size[j,1])
    dy=abs(sole.reshape(n,2,6).min(2)-x[:,16:18]).max()
    assert dy<1.e-11 and dLoad<1.e-8 and diff<1.e-10 and abs(max(pre,peak)-score['slipAll'])<1.e-10
    assert abs(pre-score['audit'][2])<1.e-10
    a=check_events(x,score)
    bearing=np.repeat(cmd[:,1],4)[:n].cumsum()*.005
    forward=vel[:,2]*np.cos(bearing)+vel[:,0]*np.sin(bearing)
    for q in score['measured']:assert abs(q['actual']-forward[q['a']:q['b']].mean())<1e-10
    return dict(path=folder.relative_to(D).as_posix(),steps=n,integrated=counts[0],recomputed=counts[1],flights=a,pre=pre,peak=peak,dh=dy,loadDelta=dLoad,slipDelta=diff,elapsed=time.time()-begin,weight=recorded)
def guard():
    if (D/'watch.stop').exists():return
    while True:
        with open('logs/guard.jsonl','rb') as f:
            f.seek(max(0,os.path.getsize(f.name)-2048));s=json.loads(f.readlines()[-1])
        if s['action']=='normal':return
        if s['action']=='throttle':time.sleep(2);return
        if time.time()-s['utc']>60:raise RuntimeError('missing telemetry')
        time.sleep(5)
def safe(p):
    guard()
    try:return one(p)
    except Exception as ex:raise RuntimeError(str(p)) from ex
def run(root,jobs):
    target=D/'evidence'/('independent_'+root+'.jsonl')
    tasks=sorted(f.parent for f in (D/root).glob('**/verified.json'))
    if target.exists():
        done={json.loads(l)['path'] for l in target.read_text(encoding='utf8').splitlines() if l}
        tasks=[p for p in tasks if p.relative_to(D).as_posix() not in done]
    start=time.time();n=0
    with target.open('a',encoding='utf8')as out,cf.ProcessPoolExecutor(jobs)as pool:
        for j,r in enumerate(pool.map(safe,tasks)):
            n+=r['steps'];print(json.dumps(r),file=out,flush=True)
            if j%12==0 or j+1==len(tasks):print(root,j+1,len(tasks),n,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for k in sys.argv[2:]:print(one(D/k),flush=True)
    else:
        for root in sys.argv[2:]:run(root,int(sys.argv[1]))

