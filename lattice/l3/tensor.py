from blend import *
from concurrent.futures import ThreadPoolExecutor
def angular(aux,rank):
 a=aux.copy()
 h0=BASE+3200
 full=np.r_[aux[h0:h0+22528],aux[-EXTRA:-176]].reshape(384,352)
 u,v,w=np.linalg.svd(full.astype('d'),full_matrices=False)
 A=(u[:,:rank]*v[:rank]).astype('f');B=w[:rank].astype('f')
 a[h0:h0+22528]=0;a[-EXTRA:-176]=0
 return a,A,B
def reinstate(z):
 a=z['aux'].copy()
 if 'angL' in z:
  g=(z['angL'].astype('d')@z['angR'].astype('d')).astype('f').ravel()
  a[BASE+3200:BASE+3200+22528]=g[:22528];a[-EXTRA:-176]=g[22528:]
 return a
def restore(z):
 q=dict(z)
 if 'Lin' in z:q['B']=(z['Lin'].astype('d')@z['B'].astype('d')@z['Lout'].astype('d')).astype('f')
 q['aux']=reinstate(z)
 if 'RBF' in z:
  a=0;xs=[]
  for i in IDS:
   b=rbf(i,np.arange(PH['sizes'][i])/PH['sizes'][i],q['P'])
   xs.append(b@q['Q'][a:a+num(i)]);a+=num(i)
  q['Q']=np.vstack(xs).astype('f')
 return q
def unpack(z):
 return expand(restore(z))
def param(z):
 return sum(v.size if k!='aux' else np.count_nonzero(v) for k,v in z.items())
def hossvd(mode,ri,ro,r,method=0):
 mean,Q,b=mkproj(mode,r)
 scale1=scale(mode);A=(b*scale1[None,:,None])
 if method==1:A/=np.linalg.norm(A.reshape(len(A),-1),axis=1)[:,None,None]
 u=np.linalg.svd(A.transpose(1,0,2).reshape(142,-1),full_matrices=False)[0][:,:ri];v=np.linalg.svd(A.reshape(-1,44),full_matrices=False)[2][:ro].T
 B=(u.T@(b*scale1[None,:,None])@v)
 B=B/np.linalg.norm(B.reshape(len(B),-1),axis=1)[:,None,None]
 z=dict(Lin=(u/scale1[:,None]).astype('f'),Lout=v.T.astype('f'),B=B.astype('f'),mu=mean.astype('f'))
 return z
def tune(mode,r,ri,ro,reg,name,arank=12,method=0,family='focus',rb=0):
 t0=time.time()
 w,p=harbor();z=hossvd(mode,ri,ro,r,method)
 z['aux'],z['angL'],z['angR']=angular(prune(body(w)),arank)
 z['P']=p
 B=restore(z)['B'].astype('d');mu=z['mu'].astype('d')
 M=(B*scale(mode)[None,:,None]).reshape(r,-1);L=M@M.T
 Z=B.transpose(1,2,0).reshape(142,-1);T=head(np.load('tmp/teacher.npy',mmap_mode='r'))
 src=[np.load('tmp/'+f+'.npz')for f in ['stats','focus']]
 use={i:src[int(family=='focus' or (family=='hy' and i in (*range(17,33),0,78,48,75)))][str(i)]for i in IDS}
 def fit(i):
  feat=use[i];n=len(feat);f=feat[:,0];X=feat[:,1:15];target=T[where(i)].astype('d')
  h=target[:,:142]-mu
  a=((X.reshape(-1,142)@Z).reshape(n,-1,r))
  rhs=(X@h).reshape(n,-1,1)
  base=(h*scale(mode)[None,:,None]).reshape(n,-1)@M.T
  penalty=np.maximum(reg*np.sum((X/scale(mode))**2,(1,2)),1e-10)
  A=a.transpose(0,2,1);sol=np.linalg.solve(A@a+L*penalty[:,None,None],A@rhs+(base*penalty[:,None])[:,:,None])[:,:,0].astype('f')
  res=sol
  if rb:
   kk=rbf(i,np.arange(n)/n,p)
   res=np.linalg.lstsq(kk,sol,rcond=1e-5)[0].astype('f')
   sol=(kk@res).astype('f')
  W=(mu+(sol.astype('d')@B.reshape(len(B),-1)).reshape(n,142,44)).astype('f')
  bias=target[:,142]+np.einsum('ti,tio->to',f,target[:,:142]-W)
  return res,bias.astype('f')
 with ThreadPoolExecutor(6)as pool:tables=list(pool.map(fit,IDS))
 z['Q'],z['Y']=[np.vstack(a) for a in zip(*tables)]
 if rb:z['RBF']=np.array([1],dtype='i')
 np.savez('tmp/'+name+'_basis.npz',**z)
 print(name,param(z),round(time.time()-t0,2),flush=True)
 return z
def session(k):
 r,ri,ro,method,reg,which,rb=k.split('_')
 z=tune('physics',int(r),int(ri),int(ro),float('1e-'+reg),k,method=int(method),family=which,rb=int(rb))
 deep(dense(*unpack(z)),suite(),k,threads=11)
if __name__=='__main__':
 for arg in sys.argv[1:]:session(arg)
