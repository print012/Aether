"""Transient offline training windows. Save state immediately before the last integration, reconstruct integrated contact arrays with that one actual step."""
from lab4 import *
STATE=mj.mjtState.mjSTATE_INTEGRATION
dir4=D/'tmp'/'starts'
dir4.mkdir(exist_ok=True)
def store_point(A,a,target,w=None,mem=None):
 assert a.pos<target<=len(a.c)*4
 p=A.jump(a,target-1,w,mem)
 state=np.empty(mj.mj_stateSize(A.m,STATE))
 mj.mj_getState(A.m,p.d,state,STATE)
 b=A.jump(p,target,w,mem)
 # Exclude callback pointers, weights, trace address and stride.
 return b,(b.st[:-48].copy(),state,b.d.ctrl.copy(),b.d.qpos.copy(),b.d.qvel.copy(),int(target))
def restore_point(A,j,record,init=None):
 b=A.point(j,init)
 s,q,u,p,v,t=record
 mj.mj_resetData(A.m,b.d);mj.mj_setState(A.m,b.d,q,STATE)
 b.d.ctrl[:]=u;mj.mj_step(A.m,b.d)
 assert np.array_equal(b.d.qpos,p)and np.array_equal(b.d.qvel,v)and abs(b.d.time-int(t)*.005)<1e-8
 assert len(s)==len(b.st)-48
 b.st[:-48]=s;b.pos=int(t)
 return b
def name(j,kind):return dir4/(key(j)+'_'+kind+'.npz')
def put(j,kind,x):
 p=name(j,kind);tmp=p.with_suffix('.partial')
 with open(tmp,'wb')as f:np.savez(f,**dict(zip('squpvt',x)))
 os.replace(tmp,p)
def get(A,j,kind):
 with np.load(name(j,kind))as f:rec=[f[k]for k in 'squpvt']
 return restore_point(A,j,rec)
def snaps(j,s):
 a=j[0];u=at(s,'stop');cr=at(s,'cruise')
 if a=='Legacy':return [('entry',cr-460),('stop',u-172)]
 if a=='Walk':return [('up',cr-1400),('down',end(s,'cruise')-120),('stop',u-216)]
 t=at(s,'race');b=end(s,'race')
 return [('run',t-368),('back',b-220)]
def make(A,j,force=False):
 a=A.point(j);ls=snaps(j,a.s)
 if all(name(j,k).exists()for k,_ in ls) and not force:return
 for kind,t in ls:
  try:a,q=store_point(A,a,t)
  except AssertionError:return
  put(j,kind,q)
  if j[2]==0:
   bb=restore_point(A,j,q)
   x=A.run(a,120,mode=1,im=2);y=A.run(bb,120,mode=1,im=2)
   assert np.array_equal(x,y),(j,t,np.abs(x-y).max())
def run(groups,arms,pool):
 A=Lab(pool);jobs=jobs4(groups,arms)
 for i,v in enumerate(A.pool.map(lambda j:make(A,j),jobs,buffersize=pool*2)):
  if i%32==31:print(i+1,len(jobs),key(jobs[i]),A.stats(),flush=True)
 print(A.stats(),flush=True)
if __name__=='__main__':run(sys.argv[1].split(','),sys.argv[2].split(','),int(sys.argv[3]))
