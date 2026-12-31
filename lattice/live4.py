"""No simulation in the relay. Both executions use the original Lattice DLL, host simulator and strict scorers."""
from core4 import *
from build4 import compiled
HOST=prev.HOST
def save_net(name,w,mem=None,formal=False,note='',dll=None):
 assert name!='L3' and w.dtype==np.float64 and w.shape==(32768,)and np.isfinite(w).all()
 so=compiled(False)if dll is None else Path(dll)
 top='models'if formal else 'tmp'
 folder=D/top;base=folder/(name+'.npz');desc=folder/(name+'.json')
 if formal:assert not base.exists()and not desc.exists()
 arrays=dict(reflex=w)
 if mem is not None:arrays.update(episode=mem)
 np.savez_compressed(base,**arrays)
 code=so.with_suffix('.c')
 v=dict(tag=name,description=note,dll=str(so.relative_to(ROOT)),shaDLL=sha(so),source=str(code.relative_to(ROOT)),shaC=sha(code),weights=str(base.relative_to(ROOT)),sha=sha(base),l3=sha(WEIGHT),slots=len(w),active=int(np.count_nonzero(w)),arrayBytes=sum(a.nbytes for a in arrays.values()),fileBytes=base.stat().st_size,utc=time.time())
 dump(desc,v)
 return v
def netinfo(tag):
 p=D/'models'/(tag+'.json')
 if not p.exists():p=D/'tmp'/(tag+'.json')
 q=read(p)
 assert sha(D/q['weights'])==q['sha'] and sha(D/q['dll'])==q['shaDLL'] and sha(D/q['source'])==q['shaC'] and q['l3']==L3HASH
 return q
def network_data(q):
 with np.load(q['weights'],allow_pickle=False)as z:return z['reflex'],z['episode'] if 'episode'in z.files else None
class ReflexPolicy(Policy):
 def __init__(self,tag):
  f=frozen()
  self.__dict__.update(vars(f))
  self.tag=tag;self.identity=L3HASH
  if tag=='L3':return
  self.info=netinfo(tag);self.relay=ct.CDLL(str(D/self.info['dll']))
  assert self.relay.originalsize()==self.nst
  self.l4,self.mem=network_data(self.info)
  assert self.l4.shape==(32768,) and self.l4.dtype==np.float64
 def emit(self,s,c,seed,h,benchmark=False,track=False):
  if self.tag=='L3':
   ans=super().emit(s,c,seed,h,benchmark=benchmark)
   ans['uses']=0;ans['four']=None;return ans
  e,b,scratch=self.get();e.reset(dict(seed=int(seed)));m,d=e.model,e.data
  q=d.qpos.copy()
  assert ahash(q)==h and d.time==0. and not d.qvel.any() and not d.xfrc_applied.any()and not d.qfrc_applied.any() and not e.native.events
  assert c.dtype==np.float64 and c.flags.c_contiguous and ahash(c)==s['intentSHA']
  ticks=len(c);raw=np.empty((ticks*4,272));tim=np.zeros((ticks,2));l2=np.empty((ticks,16))
  sensors=np.empty((ticks*4,88),'d') if track else None
  state=np.zeros(self.relay.pairsize(),'u1')
  self.relay.begin4(ptr(state),ptr(b),int(s['first']),self.net,self.impl.start_micro,self.impl.gate,ptr(self.l4),ptr(self.mem)if self.mem is not None else None,ptr(sensors)if track else None,88)
  t=time.perf_counter()
  length=HOST.simulate(ptr(m),ptr(d),ptr(scratch),ptr(state),ptr(b),ptr(self.P),ptr(self.w),None,ptr(c),4*ticks,self.relay.paired,trial.reader.measure,ptr(raw),ptr(l2),ptr(tim)if benchmark else None,m.site('skin_hand_l').id,m.site('skin_hand_r').id,0,None)
  dt=time.perf_counter()-t;n=abs(length);k=(n+3)//4;x=raw[:n]
  u=x[np.minimum(np.arange(3,k*4,4),n-1),181:225].copy()
  r=dict(raw=x,ctrl=u,timingUs=tim[:k],l2=l2[:k],first=s['first'],root=s['root'],q0=q,q0SHA=h,modelSHA=MODEL_SHA,interface='holdThen200',seed=int(seed),command=c,wall=dt,terminal=n-1 if length<0 else -1,uses=self.relay.usecount(ptr(state)),four=self.info['sha'])
  if track:r['signals']=sensors[:n]
  return r
@lru_cache(None)
def policy(tag):return ReflexPolicy(tag)

def record(job,track=False):
 arm,group,i,l,name=job
 s,c,seed,h=case(arm,group,i,l);net=policy(name);r=net.emit(s,c,seed,h,benchmark=True,track=track);r['weightSHA']=net.identity
 m=None;n=len(r['raw']);x=r['raw'];end=r['terminal']<0
 try:
  m=net.assess(r,s,arm)
 except KeyError as ex:
  if end:raise
  audit,pre=strict.certify(net.get()[0],r)
  peak=max(x[:,[2,3,10,11]].max(),pre.max())
  m=dict(early=str(ex),accepted=False,mixed=False,strict=False,fromReset=False,slipAll=peak,mixedFailures=['earlyStop','incompleteGate:'+str(ex)],audit=audit,measured=[],safety=dict(full=False))
  if peak>=.25:m['mixedFailures'].append('slip')
 assert m['safety']['full']==end and len(x)<=4*len(c)
 audit=m['audit'];assert max(audit[5:7])<1e-8
 def period(k):
  return next((v for v in m['measured']if v['tag']==k and v['completed']),{})
 sprint=period('race');cruise=period('cruise');quality=m.get('quality',{}).get('race',{})if sprint else {}
 why=list(m['allFailures'])if arm=='Clear'and 'allFailures'in m else list(m['mixedFailures'])
 if arm in ('Lane','Hard'):why+=m.get('joint',{}).get('extra',[])
 if arm=='Tempo'and not m.get('pacing',{}).get('track'):why.append('tracking')
 if arm in ('Dash','Main','Walk','Surge')and m['mixed']and not m['fromReset']:why.append('fromZero')
 if m['accepted']:why=[]
 if not why and not m['accepted']:why=['notAccepted']
 metric='legacy' if arm=='Clear'else 'pacing' if arm=='Tempo'else 'combined'if arm in ['Lane','Hard']else 'fromReset'
 j=m.get('joint',{});t=m.get('pacing',{})
 out=dict(arm=arm,index=i,side='L'if l>0 else 'R',model=name,uid=s['uid'],seed=str(seed),state=h,request=ahash(c),weight=net.identity,
  goalSteps=len(c)*4,steps=n,completed=end,passed=m['accepted'],rule=metric,why='|'.join(dict.fromkeys(why)),fromReset=m['fromReset'],legacy=m['strict'],mixed=m['mixed'],stopped=m.get('stopped',False),
  slip=m['slipAll'],rollMM=m.get('rollPeakMM'),clearanceMM=None if m.get('minClear')is None else m['minClear']*1000,liftMM=None if m.get('minLift')is None else 1000*m['minLift'],
  gapMM=m.get('expandedGap',{}).get('sinceResetMm'),firstOver=m.get('firstOverSlip'),minBodyY=x[:,81].min(),maxTilt=m.get('maxTilt'),maxThorax=m.get('maxThorax'),stopDelay=m.get('stopDelay'),
  cruise=cruise.get('actual'),middle=period('intermediate').get('actual'),race=sprint.get('actual'),want=sprint.get('want'),alternating=sprint.get('alternating'),airMs=sprint.get('flightMs'),
  raceSlip=sprint.get('peakAll'),impact=quality.get('peakBW'),penMM=quality.get('penMM'),knee=None if not quality else np.mean(quality['knee']),hip=None if not quality else np.mean(quality['hip']),armFoot=quality.get('corr'),comMM=quality.get('comZmm'),rmsVelocity=m.get('vRMSE'),rmsYaw=m.get('yawRMSE'),angle=j.get('angle'),lateralMM=j.get('lateralMM'),track=t.get('track'),tempoRMSE=t.get('rmse'),peakActuator=m.get('maxActuatorNm'),slew=np.abs(x[4:,181:225]-x[:-4,181:225]).max(initial=0),
  meanInfUs=r['timingUs'][:,0].sum()/n,physicsUs=r['timingUs'][:,1].sum()/n,elapsed=r['wall'],control=ahash(x[:,181:225]),raw=ahash(x),integrated=audit[0],recomputed=audit[1],pre=audit[2],dLoad=audit[5],dSlip=audit[6],reintegration=True)
 out.update(group=group,reflex=r['four'],changedSteps=r['uses'],strictZero=bool(m['accepted']and m['fromReset']),lifting=t.get('lift'),trackingHigh=t.get('highError'),stopShift=m.get('stopTravel'),doubleSlipCount=audit[4],loadRate=quality.get('maxLoadingBwSec'),p95=quality.get('p95BW'),heightMin=x[:,81].min(),firstOverPart=next((q['tag']for q in s['events']if m.get('firstOverSlip')is not None and 4*q['start']<round(200*m['firstOverSlip'])<=4*q['end']),None))
 return out,r,s,m
