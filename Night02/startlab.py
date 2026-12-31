"""Raw static starts only, generated without stepping; names are disjoint from all release runs."""
from scull import *
from proof import read,ahash
from bodygaps import fullgap
from clearance import gaps
def source(family,n,prior=()):
    used={h for fp in [D/'docs/public_reset_sha.json',OLD/'docs/final_fingerprints.json',pathlib.Path(r'E:\Aether_Archive\Night01_20261230\docs\public_reset_sha.json')]for d in read(fp).values() for h in d.values()}
    for fp in ['docs/clean.json','docs/added.json']:used.update(h for d in read(fp)['hashes'].values()for h in d.values())
    for fp in ['origin/plan.json','frequency/reg.json','replication/reg.json',*prior]:used.update(read(fp)['q0'].values())
    e=world();starts={};poses={};gap=[];i=0;minimum=[];offset=[]
    while len(starts)<n:
        rows=[];seeds=[]
        for j in range(i,i+384):
            seed=int.from_bytes(hashlib.sha256(f'Gale pure posture | {family} | {j}'.encode()).digest()[:7],'little')
            rng=np.random.default_rng(seed+77777);q=e.native.idle_qpos.copy()
            q[7:]+=rng.uniform(-.015,.015,44);q[4]+=.5*rng.uniform(-.01,.01);q[6]+=.5*rng.uniform(-.01,.01);q[3:7]/=np.linalg.norm(q[3:7])
            rows.append(q);seeds.append(seed)
        z=np.stack(rows)
        dist=np.minimum(fullgap(z,e)[0],gaps(z,e)[:,:9].min(1))
        for q,v,seed in zip(rows,dist,seeds):
            i+=1;gap.append(v)
            if v<0.:continue
            e.reset(dict(seed=seed));assert e.data.time==0 and np.array_equal(e.data.qpos,q) and not e.data.qvel.any()
            h=ahash(q);assert h not in used;used.add(h)
            k=family+f'{len(starts):03d}';starts[k]=seed;poses[k]=h;minimum.append(v*1000);offset.append(i-1)
            if len(starts)==n:break
    return dict(examined=i,gapsSHA=ahash(gap),gapMM=minimum,indices=offset,seeds=starts,q0=poses)
def register():
    for g,n in [('PostureFit',96),('PostureCheck',32)]:
        p=DIR/(g+'.json');assert not p.exists()
        r=source(g,n,[]if g=='PostureFit'else [DIR/'PostureFit.json'])
        dump(p,r);print(g,n,r['examined'],flush=True)
def prepare(A,family='PostureFit'):
    plan=read(DIR/(family+'.json'));m=A.m
    def start(i):
        state=np.zeros(A.size,'u1');d=mj.MjData(m)
        with A.lock:
            A.e.reset(dict(seed=list(plan['seeds'].values())[i]));A.lib_copy(d,A.e.data)
        A.lib.start_micro(addr(state),1-2*(i%2))
        return d,state,np.zeros((130,2)),dict(uid=family+str(i))
    return list(A.pool.map(start,range(len(plan['seeds']))))
def run(A,b,offset,ticks=52,hold=1):
    d,st,c,s=b
    data=mj.MjData(A.m);A.lib_copy(data,d);st=st.copy()
    obs=np.zeros(1800,'f');mu=np.empty(640,'f');ctrl=np.empty(44);l=np.empty(16)
    z=np.zeros((ticks,51));past=[];changed=0.
    for i in range(ticks):
        A.lib.fast_decide(*map(addr,[A.m,data,st,A.b,A.P,A.w,c[0],obs,mu,ctrl,l]))
        if i<hold*4:
            if not i%4:me=padded=np.clip(ctrl+offset,np.maximum(A.e.lo,data.ctrl-.0499999),np.minimum(A.e.hi,data.ctrl+.0499999))
            ctrl[:]=me
        changed=max(changed,np.max(abs(data.ctrl-ctrl)));data.ctrl[:]=ctrl;mj.mj_step(A.m,data);z[i]=data.qpos.copy()
        if i==0:past.append(ctrl.copy())
    dist,pair=fullgap(z,A.e)
    return [1000*dist.min(),np.argmin(dist),pair[dist.argmin()],dist[0]*1000,changed]
def test():
    A=Dual(WP,ACT,jobs=2);inputs=prepare(A)[:8]
    for col in [14,13,15,12,17,16]:
        for sign in ([0,1,-1] if col==14 else [1,-1]):
            d=np.zeros(44);d[col]=d[col+9]=sign*.04
            z=np.stack([run(A,b,d,24)for b in inputs])
            print(col,sign,'min',np.round(z[:,0],3),'5ms',np.round(z[:,3].min(),3),'max rate',z[:,4].max(),flush=True)
if __name__=='__main__':
    if 'register'in sys.argv:register()
    if 'test'in sys.argv:test()
