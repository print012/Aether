from engine import *
from reduce import *
PH=read('phase.json')
def where(i):
 b=PH['offset'][i];return slice(b,b+PH['sizes'][i])
def body(w):return np.concatenate([w[:BASE],w[NV:NV+3200+64*8*44],w[POST:]]).astype('f')
def head(w):return w[BASE+TAIL:].reshape(-1,143,44)
def deep(net,jobs,tag,group=V,threads=12,details=False):
 assert group in (V,F)
 t=time.time()
 def one(v):
  a,i,l=v
  spec=case(a,group,i,l);s=spec[0];r=net.emit(*spec,track=True)
  Z=basic(r,s,a);sl=r['raw'][:,[2,3,10,11]].max(1);z=np.argmax(sl)
  Z['head']=int(r['ids'][z]);Z['badIds']=sorted(set(int(h)for h in r['ids'][sl>=.25]if 0<=h<=130))
  if details:
   m=net.assess(r,s,a);Z.update(ok=m['accepted'],failure=m['mixedFailures'],clearance=m['minClear'],rise=m['minLift'],gap=m['expandedGap']['sinceResetMm'])
  return Z
 with cf.ThreadPoolExecutor(threads)as pool:out=list(pool.map(one,jobs))
 print(tag,'steps',sum(t['n']for t in out),'wall',round(time.time()-t,2),flush=True)
 for a in dict.fromkeys(j[0]for j in jobs):
  u=[j for j in out if j['arm']==a];print(a,sum(j['done']for j in u),sum(j['done']and j['peak']<.25 for j in u),sum(bool(j.get('ok'))for j in u)if details else '-',np.round([j['peak']for j in u[:5]],4),[j['badIds'][:4]for j in u[:4]],flush=True)
 dump('results/'+tag+'.json',out)
 return out
def suite(sz=4):
 return [(a,i,1-2*(i%2))for a in ['Main','Dash','Walk','Lane','Hard','Tempo','Surge']for i in [0,3,7,12,5,10,14,9,4,1,2,6,8,11,13,15][:sz]]
def dense(w,p):return Policy(None,lib('probephase'),params=(w,p))
def extract():
 w,p=harbor()
 target=np.empty(BASE+TAIL+PH['n']*UNIT,'f');target[:BASE+TAIL]=body(w)
 for i in IDS:
  v=head(target)[where(i)];a=rbf(i,np.arange(len(v))/len(v),p)
  v[:]=(a@layer(w,i).reshape(num(i),-1).astype('d')).reshape(-1,143,44)
 np.save('tmp/teacher.npy',target)
 deep(dense(target,p),suite(2),'linearTeacher')
def mkproj(mode,rank):
 d=np.load('tmp/'+mode+'_pca.npz');mu=d['mean'];Q=d['Q'][:,:rank];B=d['B'][:rank]
 return mu,Q,B
def covdata():
 z=np.memmap('tmp/features.f32',dtype='f',mode='r').reshape(-1,146)
 v=scale('physics');cal=np.load('tmp/calib.npz')
 # Empirical covariance factored by the effective current-activation phase
 t=time.time()
 data={}
 for i in IDS:
  obs=cal[str(i)];n=len(obs)
  idx=np.where(z[:,144]==i)[0];X=z[idx,:142];ph=z[idx,143];ix=np.rint(ph*n).astype(int)
  data[str(i)]=np.concatenate([obs[:,2:][:,None,:],np.zeros((n,24,142))],axis=1)
  mask=np.bincount(ix);inds=np.argsort(ix,kind='stable')
  for j,a in enumerate(np.split(X[inds],np.cumsum(mask)[:-1])):
   x=(a-obs[j,2:])/v
   if len(x)>142:
    s,U=np.linalg.eigh(x.T@x);s=s[::-1].clip(0.)**.5;u=U[:,::-1].T
   else:
    _,s,u=np.linalg.svd(x,full_matrices=False)
   r=min(len(s),24)
   data[str(i)][j,1:r+1]=u[:r]*s[:r,None]*v[None]/len(a)**.5
  if i%15==0:print(i,time.time()-t,flush=True)
 np.savez('tmp/stats.npz',**data)
def runproj(mode,rank,ranks):
 t=time.time()
 old,p=harbor();w=np.load('tmp/teacher.npy');ref=head(w)
 mu,Q,B=mkproj(mode,rank);cal=np.load('tmp/stats.npz');j=0
 test=[w.copy()for _ in ranks]
 for i in IDS:
  h=ref[where(i)].astype('d');n=len(h);a=rbf(i,np.arange(n)/n,p)
  coeff=a@Q[j:j+num(i)];j+=num(i)
  k=mu+(coeff@B.reshape(rank,-1)).reshape(n,142,44)
  s=cal[str(i)];b=s[:,0];e=s[:,1:]@(h[:,:142]-k)
  _,sv,v=np.linalg.svd(e,full_matrices=False)
  for r,m in zip(ranks,test):
   y=head(m)[where(i)];vr=v[:,:r];z=k+((h[:,:142]-k)@vr.transpose(0,2,1))@vr
   y[:,:142]=z;y[:,142]=h[:,142]+np.einsum('ti,tio->to',b,h[:,:142]-y[:,:142])
 print('project',rank,ranks,time.time()-t,flush=True)
 for r,m in zip(ranks,test):
  name='S'+str(rank)+'r'+str(r)
  deep(dense(m,p),suite(),name)
if __name__=='__main__':
 if 'extract'in sys.argv:extract()
 if 'cov'in sys.argv:covdata()
 if 'test'in sys.argv:runproj('physics',int(sys.argv[2]),[int(q) for q in sys.argv[3:]])
