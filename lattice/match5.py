"""Paired L5 assay. The only difference between arms is the algorithm choosing the next 2D step intent."""
from train5 import *
import random
NMARK={'Relay':24,'Cascade':24,'Rush':48}
def tasks5():
 return [[kind,i,l,name]for kind in NMARK for i in range(16)for l in (1,-1)for name in METH]
def name5(job):
 kind,i,l,name=job
 return f'{kind}_{i:02d}_'+('L'if l>0 else 'R')+'_'+name
def registry():
 out=[]
 for kind in NMARK:
  for i in range(16):
   for l in (1,-1):
    s,c,seed,h,_=begin5(MB,i,l,kind)
    plan=plan5(MB,i,kind,NMARK[kind])
    out.append(dict(kind=kind,index=i,leg=l,opening=ahash(c),template=ahash(plan),start=h,seed=str(seed)))
 return out
def pins5():
 path=['docs/RECALL.md','match5.py','train5.py','experience5.py','relay5.py','cadence5.py','motor.lock.json','results/budget5.json','docs/reader5.json',qpath,qpath.with_suffix('.c'),H/'pulse_step.c']
 for k in SPEC:
  path.extend([file5(k),store5(SPEC[k][0])+'.npz',store5(SPEC[k][0])+'.json'])
 return {str(p):sha(p)for p in path}
def refit_check():
 for key in SPEC:
  model,bill=reindex(key);old=learned(key)
  assert set(model)==set(old)
  for k,v in old.items():assert np.array_equal(model[k],v),(key,k)
def freeze5():
 assert not Path('recall.lock.json').exists()
 verify4()
 refit_check()
 d=dict(utc=time.time(),methods=METH,baselines=CFG,jobs=tasks5(),pins=pins5(),inputs=registry(),L4=netinfo(TAG)['sha'],L3=L3HASH)
 dump('recall.lock.json',d);print('locked L5',sha('recall.lock.json'),len(d['jobs']),flush=True)
def verify5():
 p=read('recall.lock.json')
 assert p['inputs']==registry()and p['jobs']==tasks5()and p['pins']==pins5()
 refit_check()
 return p
@lru_cache(None)
def memo(name):return learned(name)
def fresh5(job,track=False):
 kind,i,l,name=job
 model=memo(name)
 fn=lambda x,s,j:recall5(x,model)
 r,s,z=drive5(TAG,MB,i,l,kind,agent=fn,n=NMARK[kind],track=track)
 q,m=score5(r,s,z,kind,name)
 q['L3']=L3HASH;q['L4']=policy(TAG).info['sha'];q['L5']=sha(file5(name))if name in SPEC else ''
 q['physicalUs']=r['timingUs'][:,1].sum()/len(r['raw'])
 q['motorUs']=r['timingUs'][:,0].sum()/len(r['raw'])
 q['motorSteps']=r.get('uses',0)
 return q,r,s,z,m
def only5(job):
 q,r,s,z,m=fresh5(job)
 assert q['targets']==NMARK[job[0]] and q['dLoad']<1e-8 and q['dSlip']<1e-8
 return dict(id=name5(job),job=job,metrics=q,landings=m['targets5'])
FIVE=D/'results/recall.jsonl'
def archive5():
 with open(FIVE,encoding='utf8')as f:rows=[json.loads(line)for line in f]
 assert all(name5(v['job'])==v['id']for v in rows)
 assert len(rows)==len(set(v['id']for v in rows))
 return {v['id']:v for v in rows}
def verify5groups(entries):
 parts=defaultdict(list)
 for j in tasks5():
  q=entries[name5(j)];assert q['job']==j
  v=q['metrics'];assert v['agent']==j[-1] and v['targets']==NMARK[j[0]]and v['hits']==sum(a['hit']for a in q['landings'])
  assert v['L3']==L3HASH and v['L4']==netinfo(TAG)['sha']
  parts[tuple(j[:3])].append(v)
 for k,rows in parts.items():
  assert len(set((v['q0'],v['prefix'],v['goal'],v['plan'])for v in rows))==1,k
  assert len(rows)==len(METH)
 assert len(parts)==96
 return True
def run5(workers=10):
 verify4();verify5()
 cached=archive5() if FIVE.exists()else {}
 jobs=[j for j in tasks5()if name5(j)not in cached]
 random.Random(151028).shuffle(jobs)
 jobs.sort(key=lambda j:0 if j[1]in (0,2)else 1)
 t=time.time()
 print('start',len(jobs),time.time(),flush=True)
 with open(FIVE,'a',encoding='utf8')as f,cf.ProcessPoolExecutor(workers)as pool:
  for i,q in enumerate(pool.map(only5,jobs,buffersize=workers*2)):
   f.write(json.dumps(q,ensure_ascii=False,separators=(',',':'),default=lambda x:x.tolist(),allow_nan=False)+'\n')
   if i%4==3:f.flush()
   if i<2 or i%16==15:print(i+1,len(jobs),q['id'],round(time.time()-t,2),flush=True)
 data=archive5()
 assert len(data)==len(tasks5())and verify5groups(data)
 result=dict(n=len(data),steps=sum(v['metrics']['stepCount']for v in data.values()),pairs=96,verified=len(data),sha=sha(FIVE),reg=sha('recall.lock.json'),wall=time.time()-t,fresh=len(jobs),utc=time.time(),workerCount=workers)
 dump('results/execution5.json',result)
 print('end',result,flush=True)
if __name__=='__main__':
 if 'freeze'in sys.argv:freeze5()
 if 'run'in sys.argv:run5(int(sys.argv[1]))
