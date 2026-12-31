from base import *
from functools import lru_cache
# IDs map to fixed causal gates. No state or time trajectory is exported.
def index(i):
 if 33<=i<=42:return 91+2*(i-33)
 if 44<=i<=48:return 33+2*(i-44)
 if i>=91:return 111+(i-91)
 return i
def periodic(i):return 33<=i<=49 or i in (56,73,75)
def num(i):return (10 if 65<=i<=73 else 32)*(1+int(periodic(i)))
IDS=[i for i in range(131) if i not in (50,57,76,79)]
def bound(i):return slice(32*index(i),32*index(i)+num(i))
IDX=np.concatenate([np.arange(4832)[bound(i)]for i in IDS])
assert len(np.unique(IDX))==len(IDX)
def layer(w,id):
 off=index(id)
 a=BASE+off*32*UNIT if off<80 else NV+3200+64*8*44+(off-80)*32*UNIT
 return w[a:a+num(id)*UNIT].reshape(-1,143,44)
def rbf(i,phase,p):
 n=num(i);width=p[320+i-91 if i>=91 else 160+i]
 u=phase[:,None].astype('d')*n-np.arange(n)
 if periodic(i):u=(u+n/2)%n-n/2
 a=np.exp(-(u/width)**2)*(abs(u)<=5*width)
 return a/a.sum(1,keepdims=True)
def setup():
 z=np.memmap('tmp/features.f32',dtype='f',mode='r').reshape(-1,146)
 outcomes={};t0=time.time()
 for i in IDS:
  row=z[z[:,144]==i]
  vals,inv,c=np.unique(row[:,143],return_inverse=True,return_counts=True)
  a=np.zeros((len(c),142),'d');np.add.at(a,inv,row[:,:142])
  a/=c[:,None]
  outcomes[str(i)]=np.c_[vals,c,a]
  print(i,len(row),len(c),num(i),round(abs(a).max(),2),flush=True)
 np.savez('tmp/calib.npz',**outcomes)
 print(time.time()-t0)
def scale(mode):
 if mode=='uniform':return np.ones(142)
 if mode=='physics':return np.r_[.005,np.full(3,.018),np.full(44,.046),.13,.04,.065,.4,.5,.4,np.full(44,.65),np.full(44,.046)]
 if mode=='tight':return np.r_[.003,np.full(3,.01),np.full(44,.02),.09,.025,.06,.3,.35,.3,np.full(44,.5),np.full(44,.02)]
 if mode=='locomotion':
  return np.r_[.003,np.full(3,.009),np.full(12,.017),np.full(18,.012),np.full(14,.019),.13,.035,.075,.4,.4,.4,np.full(12,.45),np.full(18,.24),np.full(14,.8),np.full(30,.016),np.full(14,.03)]
 raise KeyError(mode)
def pca(mode,limit=520):
 w,p=harbor();s=scale(mode);x=matrices(w)[IDX,:142].astype('d')
 mean=x.mean(0);x-=mean
 a=(x*s[None,:,None]).reshape(len(x),-1)
 t=time.time();e,Q=np.linalg.eigh(a@a.T);print('eig',time.time()-t,e[-1],flush=True)
 Q=Q[:,::-1][:,:limit].copy();B=(Q.T@x.reshape(len(x),-1)).reshape(-1,142,44)
 np.savez('tmp/'+mode+'_pca.npz',mean=mean,Q=Q,B=B,sing=e[::-1])
 print(mode,time.time()-t,len(Q),flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  if arg=='setup':setup()
  else:pca(arg)
