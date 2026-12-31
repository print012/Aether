from core4 import *
from build4 import compiled
from dataclasses import dataclass
def pt(a):
 if a is None:return None
 if hasattr(a,'ctypes'):assert a.flags.c_contiguous and a.dtype==np.float64
 return ptr(a)
def zeros():return np.zeros(32768,dtype='d')
def event(s,name):return next(x for x in s['events']if x['tag']==name)
def at(s,name):return 4*event(s,name)['start']
def end(s,name):return 4*event(s,name)['end']
def phase(s,t):return next((v['tag']for v in s['events']if v['start']*4<=t<v['end']*4),'end')
def slip(y):return y[:,10:14].max(1)
def lo(y):return np.minimum(y[:,8:10],y[:,40:42])
def hi(y):return np.maximum(y[:,8:10],y[:,40:42])
def bw(y):return np.maximum(y[:,8:10].sum(1),y[:,40:42].sum(1))/441.405855
def chunks(a):
 b=np.diff(np.r_[0,a,0])
 return list(zip(np.where(b>0)[0],np.where(b<0)[0]))
def cluster(y,column=0):
 p=np.r_[0,np.where(np.diff(y[:,column])!=0)[0]+1,len(y)]
 return [(i,j,int(y[i,column]))for i,j in zip(p,p[1:])]
@dataclass
class Point:
 d:object
 st:object
 c:object
 s:dict
 pos:int
 job:tuple
class Lab:
 def __init__(self,jobs=14,version=None):
  self.e=world();self.m=self.e.model;self.b=box(self.e)
  self.base=frozen();self.api=self.base.impl
  self.dll=compiled()if version is None else Path(version)
  self.lib=ct.CDLL(str(self.dll));self.size=self.lib.pairsize()
  assert self.lib.originalsize()==self.base.nst
  self.pool=cf.ThreadPoolExecutor(jobs);self.local=threading.local()
  self.lock=threading.Lock();self.steps=0;self.wall=0.;self.t0=time.time()
 def map(self,fn,items):return list(self.pool.map(fn,items,buffersize=48))
 def point(self,job,init=None):
  assert job[1]in TRAIN+DEVS+EX,job
  s,c,seed,h=case(*job)if init is None else init
  d=mj.MjData(self.m)
  with self.lock:
   self.e.reset(dict(seed=int(seed)));assert ahash(self.e.data.qpos)==h
   mj.mj_copyData(d,self.m,self.e.data)
  state=np.zeros(self.size,'u1')
  self.lib.begin4(ptr(state),ptr(self.b),int(s['first']),self.base.net,self.api.start_micro,self.api.gate,None,None,None,0)
  return Point(d,state,c,s,0,job)
 def run(self,a,n=0,w=None,mode=2,keep=False,mem=None,im=0,pulse=None):
  if w is not None:assert len(w)==32768
  tl=self.local
  if not hasattr(tl,'tmp'):tl.d=mj.MjData(self.m);tl.tmp=mj.MjData(self.m)
  d=mj.MjData(self.m)if keep else tl.d
  st=np.empty_like(a.st)
  maxn=len(a.c)*4-a.pos
  if not n:n=maxn
  n=int(min(n,maxn))
  assert n>=0
  if pulse is not None:assert pulse.shape==(n,3)
  rows=np.empty((n,152),'d')if mode else None
  begin=time.perf_counter()
  t=self.lib.research(ptr(self.m),ptr(d),ptr(a.d),ptr(st),ptr(a.st),ptr(self.b),ptr(self.base.P),ptr(self.base.w),ptr(a.c[a.pos//4:]),n,pt(w),pt(mem),pt(rows),int(mode),ptr(tl.tmp),int(im),pt(pulse))
  with self.lock:self.steps+=abs(t);self.wall+=time.perf_counter()-begin
  if keep:
   assert t>=0,(t,n,a.job,a.pos)
   return Point(d,st,a.c,a.s,a.pos+t,a.job)
  return rows[:t if t>=0 else -t-1]if mode else t
 def jump(self,a,target,w=None,mem=None):
  if target==a.pos:return a
  return self.run(a,target-a.pos,w,mode=0,keep=True,mem=mem)
 def stats(self):return dict(steps=self.steps,wall=time.time()-self.t0,workerSeconds=self.wall)
 def stop(self):self.pool.shutdown()
def report(y,t0=0,cols=(0,1,2,3,4,5,8,9,10,11,12,13,14,15,18,19,33,34,35,36),j0=0,j1=None,every=1):
 for j in range(j0,j1 or len(y),every):print(j+t0,' '.join('%.4g'%y[j,k] for k in cols))
if __name__=='__main__':
 A=Lab(3)
 j=('Main',F,0,1)
 a=A.point(j);b=A.run(a,1000,keep=True,mode=0)
 y=A.run(a,2500,zeros(),im=2)
 v=A.run(b,1500,im=2)
 assert np.array_equal(v,y[1000:]),np.max(abs(v-y[1000:]))
 z=A.base.emit(*case(*j))['raw']
 assert np.array_equal(z[:2500,181:225],y[:,64:108])
 assert np.array_equal(z[:2500,87:131],y[:,108:152])
 y=A.run(a,im=2)
 print('zero',np.max(abs(y[:,64:108]-z[:,181:225])),np.max(abs(y[:,108:152]-z[:,87:131])),A.stats())
 print('phase',[(k,b-i)for i,b,k in cluster(y)][:32])
