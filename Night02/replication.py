"""Additional independent-start replication of the exact four-practice algorithm."""
from study import *
from proof import confirm
from replfeet import Feet
import replproof as rp
DEST=D/'replication'
def records():
    rows={}
    for i in range(16,48):
        loc=locate(acquisition(i));r=read(loc/'verified.json')
        assert sha(loc/'decisions.npz')==r['files']['decisions.npz']
        data=inline_npz(loc/'decisions.npz')
        assert not data['failed']
        rows[i]=make_xy(data)
    return rows
def buildmodels(save):
    t=records();cost=read('study/frozen.json')['cost'];opts={}
    for j in range(8):
        ids=list(range(16+4*j,20+4*j));X,U=(np.concatenate(x)for x in zip(*(t[i] for i in ids)))
        for k in ['Full','Scramble']:
            model=k+str(j)
            filename=DEST/'learners'/(model+'.npz')
            ts=time.perf_counter();f,config=armfit(X,U,k);elapsed=time.perf_counter()-ts
            if save:np.savez(filename,**f)
            else:
                g=inline_npz(filename)
                for key,v in f.items():assert np.array_equal(v,g[key]),(model,key)
            opts[model]=dict(name=model,algorithm=k,part=j,indices=ids,examples=len(X),seconds=elapsed,
                physics=sum(cost[str(i)]['steps']for i in ids),sha=sha(filename))
    return opts
def freeze():
    assert not (DEST/'reg.json').exists()
    (DEST/'learners').mkdir(parents=True,exist_ok=True)
    prior=[D/'docs/public_reset_sha.json',OLD/'docs/final_fingerprints.json',Path(r'E:\Aether_Archive\Night01_20261230\docs\public_reset_sha.json')]
    used={h for f in prior for z in read(f).values()for h in z.values()}
    for f in ['docs/clean.json','docs/added.json']:used.update(h for z in read(f)['hashes'].values()for h in z.values())
    used.update(read('frequency/reg.json')['q0'].values())
    starts={};hashes={};goals={};e=world()
    for i in range(16):
        key=f'Replicate{i:03d}'
        seed=int.from_bytes(hashlib.sha256(f'Night02 replication, independent roots | {i}'.encode()).digest()[:7],'little')
        e.reset(dict(seed=seed));h=ahash(e.data.qpos);assert h not in used;used.add(h)
        starts[key]=seed;hashes[key]=h;goals[key]=ahash(task(i,'Replicate',16))
    cfg=read('study/plan.json');confirm(cfg['pins'])
    fs=['replication.py','replfeet.py','repldeploy.py','replproof.py','docs/REPLICATION.md','study/plan.json','study/frozen.json','public/frozen.json']
    dump(DEST/'reg.json',dict(starts=starts,q0=hashes,goals=goals,models=buildmodels(True),pins=proof.pinned(fs),levels=8,n=512,utc=time.time()))
def ids():
    return [(i,leg,mode+str(j)) for i in range(16)for leg in [1,-1]for j in range(8)for mode in ['Full','Scramble']]
def place(key):
    i,leg,code=key
    return DEST/code/('Replicate%03d_'%i+('L'if leg>0 else 'R'))
@lru_cache(maxsize=1)
def motor():
    info=read(DEST/'reg.json');groups['Replicate']=info['starts']
    return Feet('models/Gale.npz','actorGale',jobs=1)
def evaluate(arg):
    key,action=arg;i,leg,code=key
    folder=place(key);wp='models/Gale.npz';actor='actorGale'
    if action=='hash' or action=='run' and (folder/'verified.json').exists():return rp.verify(folder,wp,actor,None,None,filesOnly=True)
    motor0=motor();f=DEST/'learners'/(code+'.npz')
    info=read(DEST/'reg.json');assert sha(f)==info['models'][code]['sha']
    course=task(i,'Replicate',16);assert ahash(course)==info['goals']['Replicate%03d'%i]
    r=motor0.trial('Replicate',i,leg,agent(course,inline_npz(f)),num=16,formal=True)
    r['test']=True;r['course']=course
    s=combine_spec(r)
    fn=rp.run if action=='run' else rp.verify
    return fn(folder,wp,actor,s,r['cmd'],r)
def execute(mode,jobs):
    confirm(read(DEST/'reg.json')['pins']);confirm(read('study/plan.json')['pins'])
    if mode!='run':buildmodels(False)
    t=time.time();rows=proof.launch([(key,mode)for key in ids()],evaluate,jobs)
    z=[sha(place(k)/'verified.json')for k in ids()]
    if mode=='run':dump(DEST/'results.json',dict(checks=z,n=len(z),steps=sum(v['steps']for v in rows),start=t,done=time.time(),seal=sha(DEST/'reg.json')))
    else:
        p=read(DEST/'results.json');assert p['checks']==z and p['seal']==sha(DEST/'reg.json')
def stats():
    from book import write_csv
    rows=[]
    for key in ids():
        i,leg,code=key
        path=place(key);m=read(path/'score.json');v=m['footwork']
        rows.append(dict(algorithm=code[:-1],part=int(code[-1]),family=i,side=leg,path=path.relative_to(D).as_posix(),mean=v['mean'],worst=v['max'],hits=v['hits'],strict=v['pass5'],gait=m['mixed'],faults='|'.join(m['mixedFailures'])))
    write_csv('evidence/replicas.csv',rows)
    def crossed(field):
        x=np.array([r[field]for r in rows],float).reshape(16,2,8,2)
        d=np.diff(x.mean(1),axis=2)[:,:,0]*(-1.)
        g=np.random.default_rng(22039);v=[]
        for i in range(20):
            a=g.integers(0,16,size=(1500,16,1));b=g.integers(0,8,size=(1500,1,8))
            v.extend(np.mean(d[a,b],axis=(1,2)))
        return dict(delta=d.mean(),ci=np.percentile(v,[2.5,97.5]),Full=x[:,:,:,0].mean((0,1)),Scramble=x[:,:,:,1].mean((0,1)))
    data={k:crossed(k)for k in ('mean','worst','hits','strict','gait')}
    dump('evidence/replicas.json',data);print(data['strict'],data['mean'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='stats':stats()
    else:execute(sys.argv[1],int(sys.argv[2]))


