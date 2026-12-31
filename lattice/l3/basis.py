from surrogate import *
def weighted(mode,rank,lam,name,split=0,take=14,lim=8,statsfile='stats'):
 start=time.time();O,p=harbor();orig=np.load('tmp/teacher.npy');ref=head(orig)
 m,_,b=mkproj(mode,rank)
 s=scale(mode)
 stats=np.load('tmp/'+statsfile+'.npz')
 b=(b/np.linalg.norm((b*s[None,:,None]).reshape(rank,-1),axis=1)[:,None,None]).astype('f').astype('d');m=m.astype('f').astype('d')
 aweights=np.ones(44);aweights[30:]=[1.6,1.6,1.1,1.8,1.85,1.5,1.65]*2
 if not split:aweights[:]=1
 B=(b*s[None,:,None]*aweights[None,None,:]).reshape(rank,-1)
 T=(b*aweights[None,None,:]).transpose(1,2,0).reshape(142,-1)
 diag=B@B.T
 def one(i):
  block=ref[where(i)].astype('d')
  f=stats_all[i]
  y=block[:,:142]-m
  base=((y*s[None,:,None]*aweights[None,None,:]).reshape(len(f),-1)@B.T)
  A=f[:,1:take+1]
  # Optimize shared feedback coefficients on observed perturbations and regularize against off-manifold teacher gains.
  D=(A.reshape(-1,142)@T).reshape(len(f),take*44,rank)
  tar=((A@y)*aweights).reshape(len(f),-1,1)
  At=D.transpose(0,2,1)
  reg=np.maximum(1e-11,lam*((A/s)**2).sum((1,2)))
  G=At@D+reg[:,None,None]*diag
  rhs=At@tar+reg[:,None,None]*base[:,:,None]
  coef=np.linalg.solve(G,rhs)[:,:,0].astype('f')
  K=(coef.astype('d')@b.reshape(rank,-1)).reshape(-1,142,44)+m
  K=K.astype('f')
  intercept=block[:,142]+np.einsum('ti,tio->to',f[:,0],block[:,:142]-K)
  return coef,intercept.astype('f')
 stats_all={i:stats[str(i)]for i in IDS}
 with cf.ThreadPoolExecutor(lim)as pool:out=list(pool.map(one,IDS))
 Q,Y=[np.vstack(k)for k in zip(*out)]
 model=dict(Q=Q,B=b.astype('f'),Y=Y,mu=m.astype('f'),aux=body(O),P=p)
 np.savez('tmp/'+name+'_basis.npz',**model)
 print(name,'params',sum(a.size for a in model.values()),'fit',round(time.time()-start,2),flush=True)
 return model
def expand(z):
 b=z['B'];Q=z['Q'];y=z['Y'];mu=z['mu']
 K=np.empty((len(Q),143,44),'f')
 for i in range(0,len(Q),512):
  sl=slice(i,i+512)
  K[sl,:142]=(Q[sl].astype('d')@b.astype('d').reshape(len(b),-1)).reshape(-1,142,44)+mu
 K[:,142]=y
 return np.r_[z['aux'],K.ravel()],z['P']
def run(name):
 mode,r,reg,split=name.replace('e-','e~').split('-');reg=reg.replace('~','-')
 z=weighted(mode,int(r),float(reg),name,int(split))
 net=dense(*expand(z))
 deep(net,suite(),name)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
