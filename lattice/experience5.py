"""Episode collection, learned inverse models and equal-exposure controls. No model receives a future state."""
from relay5 import *
import random
def actions5(family,i,worldidx,n=32):
 # Both action streams use independent draws, never a target landing label.
 seed=int.from_bytes(hashlib.sha256(f'blind motor practice 5 {family} {i}'.encode()).digest()[:7],'little')
 rng=np.random.default_rng(seed);d=rng.uniform(.209,.309,n);a=rng.uniform(-.352,.352,n)
 if worldidx=='separate':
  if i%2==0:a[:]=0.
  else:d[:]=.244
 elif worldidx=='joint':pass
 else:raise KeyError(worldidx)
 return np.column_stack([d,a])
def trial_practice(job):
 tag,g,i,kind,mode,n=job;leg=1-2*((i//2)%2)
 act=actions5(g,i,mode,n);r,s,meta=drive5(tag,g,i,leg,kind,practice=act,n=n)
 X,U=learnrows(r,meta)
 m=strict.mixed(r,s,world())
 x=r['raw']
 cost=dict(job=job,group=g,index=i,side=leg,n=len(X),complete=r['terminal']<0,steps=len(x),wall=r['wall'],control=ahash(x[:,181:225]),q0=r['q0SHA'],command=ahash(r['command']),samples=ahash(np.column_stack([X,U])),issued=ahash(act),zero=m['fromReset'],failures=m['mixedFailures'],audit=m['audit'])
 return X,U,cost
def collect5(tag,kind,mode,g=MEM,episodes=16,workers=12,n=32,file=None):
 tasks=[(tag,g,i,kind,mode,n)for i in range(episodes)];start=time.time()
 with cf.ProcessPoolExecutor(workers)as pool:items=list(pool.map(trial_practice,tasks))
 X=np.vstack([v[0]for v in items]);U=np.vstack([v[1]for v in items])
 rows=[v[2] for v in items]
 data=dict(tag=tag,kind=kind,mode=mode,group=g,episodes=episodes,n=n,states=len(X),steps=sum(v['steps']for v in rows),seconds=sum(v['wall']for v in rows),elapsed=time.time()-start,rows=rows,complete=sum(v['complete']for v in rows),zero=sum(v['zero']for v in rows),reflex=netinfo(tag)['sha']if tag!='L3'else None,weights=L3HASH)
 if mode=='separate':
  assert np.all((U[:,1]==0)|(U[:,0]==.244))
 if file:
  np.savez_compressed(file+'.npz',X=X,U=U,counts=np.array([u['n']for u in rows]))
  data['archive']=file+'.npz';data['hash']=sha(data['archive'])
  dump(file+'.json',data)
 print('sampled',tag,kind,mode,len(X),data['steps'],round(data['elapsed'],2),data['complete'],data['zero'],flush=True)
 return X,U,data
def features5(X,form):
 x=np.asarray(X)
 if form=='little':return x[...,:2]
 if form=='linear':return x
 # Separate geometry functions of each component reduce spurious interactions.
 u=geometry(X)
 if form in ['geo','combined','product','mix1']:
  x=np.concatenate([u,x[...,2:]],-1)
 if form=='geo':return x
 if form=='mix1':
  a=x[...,0:3];b=x[...,3:6];i,j=l5mask(3)
  return np.concatenate([x,a[...,i]*a[...,j],b[...,i]*b[...,j]],-1)
 if form in ['squared','combined','product','joint']:
  n=6 if form!='product'else 10
  i,j=l5mask(n);a=x[...,:n]
  return np.concatenate([x,a[...,i]*a[...,j]],-1)
 raise ValueError(form)
def memory_fit(X,U,form='squared',mode='inverse',control='aligned',reg=.003):
 start=time.perf_counter();x=X.copy();u=U.copy()
 if control=='scramble':
  x[:,2:]=np.random.default_rng(936511).permutation(x[:,2:],axis=0)
 if control=='local':x[:,2:]=0
 if control=='action':u=np.random.default_rng(87502).permutation(u,axis=0)
 inputs=features5(x,form);offset=inputs.mean(0);sd=np.clip(inputs.std(0),1.e-6,None)
 values=(inputs-offset)/sd
 target=u if mode=='inverse'else u-geometry(x)
 center=target.mean(0);ridge=values.T@values+reg*len(x)*np.eye(len(sd))
 weight=np.linalg.solve(ridge,values.T@(target-center))
 model=dict(form=form,mode=mode,control=control,reg=reg,offset=offset,sd=sd,weight=weight,center=center)
 return model,time.perf_counter()-start
def recall5(x,model):
 if model is None:return geometry(x)
 if model['mode']=='geometry':return geometry(x)*[1.,model['scale']]
 v=features5(x,model['form']);feat=(v-model['offset'])/model['sd']
 y=feat@model['weight']+model['center']
 if model['mode']=='relative':y+=geometry(x)
 return y
def from_disk(path):
 with np.load(path,allow_pickle=False)as z:
  return {k:(z[k].item() if z[k].ndim==0 else z[k])for k in z.files}
def episode5(job):
 tag,g,i,l,kind,key,model,strong=job
 fn=lambda x,s,j:recall5(x,model)
 r,s,n=drive5(tag,g,i,l,kind,agent=fn)
 if strong:q,m=score5(r,s,n,kind,key)
 else:
  errors=[];loaded=[]
  for t,point in zip(n['post'],n['targets']if n['targets']is not None else []):
   side=int(t[0]<0);idx=int(t[33]-1)
   obs=r['raw'][idx]
   errors.append(np.linalg.norm(obs[29+3*side:32+3*side:2]-point)*1000)
   loaded.append(min(obs[side],obs[8+side])>=30)
  ok=int(sum(np.array(loaded,dtype=bool)&(np.array(errors)<=5)))
  q=dict(index=i,leg=l,agent=key,hits=ok,meanMM=np.mean(errors)if errors else 999.,maxMM=max(errors,default=999.),completed=r['terminal']<0,passed=ok==24,stepCount=len(r['raw']),wall=r['wall'],prefix=n['prefix'],goal=ahash(n['targets'])if n['targets']is not None else None)
 return q
def evaluation5(tag,g,kind,methods,strong,jobs=10,n=6):
 assert g==MV
 pairs=[(tag,g,i,l,kind,key,model,strong) for i in range(n)for l in (1,-1)for key,model in methods.items()]
 start=time.time()
 with cf.ProcessPoolExecutor(jobs)as pool:
  z=list(pool.map(episode5,pairs,buffersize=jobs*2))
 for i in range(0,len(z),len(methods)):
  assert len(set((v['prefix'],v['goal'])for v in z[i:i+len(methods)]))==1
 for a in methods:
  r=[v for v in z if v['agent']==a]
  print(kind,a,len(r),sum(v['passed'] for v in r),sum(v.get('motion',0)for v in r),sum(v['hits']for v in r),round(np.mean([v['meanMM']or 99 for v in r]),4),round(max(v['maxMM']or 99 for v in r),4),round(time.time()-start,1),flush=True)
 return z
def deb(tag):
 p='tmp/xb_'+tag
 if not Path(p+'.npz').exists():collect5(tag,'Relay','separate',MEM,16,10,32,p)
 with np.load(p+'.npz')as z:X,U=z['X'],z['U']
 methods={'geometry':None,'damped':dict(mode='geometry',scale=.8)}
 for form,mode in [('linear','inverse'),('squared','inverse'),('combined','inverse'),('combined','relative'),('geo','inverse'),('mix1','relative'),('product','inverse')]:
  methods[form+'_'+mode]=memory_fit(X,U,form,mode)[0]
 methods['scramble']=memory_fit(X,U,control='scramble')[0]
 z=evaluation5(tag,MV,'Relay',methods,False,10,n=4);dump('fit/firstL5.json',z)
if __name__=='__main__':deb(sys.argv[1])
