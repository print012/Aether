from missions import *
from buildhour import lib,gemlib
from deploy import box
from functools import lru_cache
import concurrent.futures as cf,threading
from criteria import pacing,proof_grade
from trial import validate,model_sha,MODEL_SHA
HOST=ct.CDLL(str(lib('host')))
class Policy:
 def __init__(self,path=WP,dll=HD,params=None):
  self.file=path;self.dll=dll
  self.impl=ct.CDLL(str(dll))
  if params is None:
   with np.load(path,allow_pickle=False)as d:
    self.w=np.ascontiguousarray(d['w'],dtype='f');self.P=np.ascontiguousarray(d['P'],dtype='d')
    self.cfg=np.ascontiguousarray(d['arch_cfg'],dtype='i') if 'arch_cfg'in d else None
  else:self.w,self.P=params;self.cfg=None
  self.net=self.impl.c_step_decide if self.cfg is not None else self.impl.fast_decide
  self.local=threading.local()
  self.nst=self.impl.c_state_size() if self.cfg is not None else self.impl.msize(0)
  if self.cfg is None:assert len(self.w)==self.impl.msize(7)
  assert self.P.flags.c_contiguous and self.w.flags.c_contiguous and self.w.dtype==np.float32
 def get(self):
  if not hasattr(self.local,'state'):
   e=world()
   assert model_sha(e.model)==MODEL_SHA
   self.local.state=(e,box(e),mj.MjData(e.model))
  return self.local.state
 def emit(self,s,c,seed,h,benchmark=False,track=False):
  e,b,scratch=self.get();e.reset(dict(seed=int(seed)));m,d=e.model,e.data
  q=d.qpos.copy()
  assert ahash(q)==h and d.time==0. and not d.qvel.any() and not d.xfrc_applied.any()and not d.qfrc_applied.any() and not e.native.events
  assert c.dtype==np.float64 and c.flags.c_contiguous and ahash(c)==s['intentSHA']
  state=np.zeros(self.nst,'u1')
  if self.cfg is None:self.impl.start_micro(ptr(state),int(s['first']))
  else:self.impl.c_reset(ptr(state),ptr(b),int(s['first']))
  ticks=len(c);raw=np.empty((ticks*4,272));tim=np.zeros((ticks,2));l2=np.empty((ticks,16));ids=np.zeros(ticks*4,'i')if track else None
  t=time.perf_counter()
  length=HOST.simulate(ptr(m),ptr(d),ptr(scratch),ptr(state),ptr(b),ptr(self.P),ptr(self.w),ptr(self.cfg)if self.cfg is not None else None,ptr(c),4*ticks,self.net,trial.reader.measure,ptr(raw),ptr(l2),ptr(tim)if benchmark else None,m.site('skin_hand_l').id,m.site('skin_hand_r').id,0,ptr(ids)if track else None)
  dt=time.perf_counter()-t;n=abs(length);k=(n+3)//4;x=raw[:n]
  u=x[np.minimum(np.arange(3,k*4,4),n-1),181:225].copy()
  r=dict(raw=x,ctrl=u,timingUs=tim[:k],l2=l2[:k],first=s['first'],root=s['root'],q0=q,q0SHA=h,modelSHA=MODEL_SHA,interface='holdThen200',seed=int(seed),command=c,wall=dt,terminal=n-1 if length<0 else -1)
  if track:r['ids']=ids[:n]
  return r
 def assess(self,r,s,arm):
  m=strict.mixed(r,s,self.get()[0])
  if arm in ['Lane','Hard']:
   z=proof_grade(m,r['raw'],s,arm);m['joint']=z;ok=z['combined']
  elif arm=='Tempo':
   z=pacing(m,r['raw'],r['command'],r['command'],s);m['pacing']=z;ok=z['strict']
  elif arm=='Clear':ok=m['strict']
  else:ok=m['fromReset']
  m['accepted']=bool(ok)
  return m
def basic(r,s,arm):
 x=r['raw'];n=len(x);a=next((z for z in s['events']if z['tag']=='race'),None)
 sl=x[:,[2,3,10,11]].max(1);j=int(sl.argmax());t=next(z for z in s['events'] if z['start']*4<=j<z['end']*4)
 run=x[4*a['start']:4*a['end']]if a else x[:0]
 return dict(uid=s['uid'],arm=arm,n=n,done=r['terminal']<0,peak=float(sl[j]),peakTime=.005*(j+1),phase=t['tag'],above=int((sl>=.25).sum()),height=float(x[-1,81]),heading=float(np.arctan2(x[-1,55],x[-1,61])),v=float(np.mean(run[:,25])) if len(run)else 0.,timer=r['wall'])
def select(key):
 if key=='Harbor':return Policy()
 if key=='Gemini':return Policy(CP,gemlib())
 if (D/'models'/(key+'.npz')).exists():
  from export import load
  return load(key)
 return Policy('tmp/'+key+'.npz')
def screen(key,jobs,threads=10,group=V,deep=False):
 assert group in (F,V)
 model=select(key);t=time.time()
 def work(job):
  a,i,l=job;inputs=case(a,group,i,l)
  r=model.emit(*inputs);s=inputs[0];z=basic(r,s,a)
  if deep:
   m=model.assess(r,s,a);z.update(strict=m['accepted'],fails=m['mixedFailures'],initial=m['expandedGap']['sinceResetMm'])
  return z
 with cf.ThreadPoolExecutor(threads)as pool:out=list(pool.map(work,jobs))
 print(key,round(time.time()-t,2),sum(q['n']for q in out),flush=True)
 for a in dict.fromkeys(j[0]for j in jobs):
  u=[q for q in out if q['arm']==a];print(a,len(u),'complete',sum(j['done']for j in u),'peak ok',sum(j['peak']<.25 and j['done']for j in u),'strict',sum(j.get('strict',False)for j in u)if deep else '-','worst',round(max(j['peak']for j in u),3),'examples',[(round(j['peak'],3),j['phase'],round(j['n']/200,1))for j in u[:2]],flush=True)
 return out
if __name__=='__main__':
 for name in sys.argv[1:]:
  work=[(a,i,1-2*(i%2))for a in ['Main','Dash','Walk','Lane','Hard','Tempo','Surge']for i in (0,3,7,12)]
  dump('results/probe_'+name+'.json',screen(name,work,14))
