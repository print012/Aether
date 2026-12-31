"""Separate disturbance benchmark. No force schedule enters a decision or any unforced launch."""
from live4 import *
from diagnose import sequence
import gustloop
def dynamics(key):
 cfg=read('docs/force_binaries.json')[key];p=D/cfg['path']
 assert sha(p)==cfg['sha']and sha(p.with_suffix('.c'))==cfg['source']
 return ct.CDLL(str(p))
TURB=dynamics('pressHost')
REINT=dynamics('pressVerify')
def waves(group,i,l,level,kind='side'):
 s,c,seed,h=case('Main',group,i,l);u=next(ev for ev in s['events']if ev['tag']=='race')
 t=u['start']*4+438+(i*37)%104
 sign=l*(1-2*(i%2));p=np.zeros((len(c)*4,3))
 amp=level*(1.-np.cos(2*np.pi*(.5+np.arange(16))/16.))
 if kind=='side':p[t:t+16,0]=sign*amp
 elif kind=='fore':p[t:t+16,2]=sign*amp
 elif kind=='oblique':
  p[t:t+16,0]=sign*amp*.8;p[t:t+16,2]=(1-2*((i//2)%2))*amp*.6
 else:raise KeyError(kind)
 s=dict(s,pulseSHA=ahash(p),scenario='stress',begin=t,end=t+16,meanN=level,direction=kind)
 return s,c,seed,h,p
def rollforce(net,s,c,seed,h,wind,track=False):
 e,b,scratch=net.get();e.reset(dict(seed=int(seed)));m,d=e.model,e.data
 assert model_sha(m)==MODEL_SHA and not d.time and not d.xfrc_applied.any()and not d.qfrc_applied.any() and not d.qvel.any()and not e.native.events
 q=d.qpos.copy();assert ahash(q)==h and ahash(c)==s['intentSHA']and ahash(wind)==s['pulseSHA']
 n=len(c);raw=np.empty((4*n,272));l2=np.empty((n,16));tim=np.zeros((n,2))
 signal=None
 if net.tag=='L3':
  st=np.zeros(net.nst,'u1');net.impl.start_micro(ptr(st),int(s['first']));fun=net.net
 else:
  st=np.zeros(net.relay.pairsize(),'u1')
  signal=np.empty((4*n,88)) if track else None
  net.relay.begin4(ptr(st),ptr(b),int(s['first']),net.net,net.impl.start_micro,net.impl.gate,ptr(net.l4),ptr(net.mem)if net.mem is not None else None,ptr(signal)if track else None,88)
  fun=net.relay.paired
 start=time.perf_counter()
 length=TURB.simulate(ptr(m),ptr(d),ptr(scratch),ptr(st),ptr(b),ptr(net.P),ptr(net.w),None,ptr(c),4*n,fun,trial.reader.measure,ptr(raw),ptr(l2),ptr(tim),m.site('skin_hand_l').id,m.site('skin_hand_r').id,0,None,ptr(wind))
 elapsed=time.perf_counter()-start;n=abs(length);k=(n+3)//4;x=raw[:n]
 assert np.array_equal(x[:,19],np.max(abs(wind[:n]*.70),axis=1))
 u=x[np.minimum(np.arange(3,k*4,4),n-1),181:225].copy()
 r=dict(raw=x,ctrl=u,timingUs=tim[:k],l2=l2[:k],first=s['first'],root=s['root'],q0=q,q0SHA=h,modelSHA=MODEL_SHA,interface='holdThen200',seed=int(seed),command=c,wall=elapsed,terminal=n-1 if length<0 else -1,pulse=wind,weightSHA=L3HASH)
 if signal is not None:r['signals']=signal[:n]
 return r
def certify_force(r,s):
 u=r['raw'];e=world();m=e.model;e.reset(dict(seed=r['seed']))
 assert ahash(r['pulse'])==s['pulseSHA'] and model_sha(m)==MODEL_SHA and np.array_equal(e.data.qpos,r['q0'])
 assert e.data.time==0 and not e.data.qvel.any()and not e.data.xfrc_applied.any()
 gustloop.validate(r,e,r['pulse'])
 scratch=mj.MjData(m);out=np.zeros(8+2*len(u))
 rc=REINT.certify(ptr(m),ptr(e.data),ptr(scratch),ptr(u),len(u),ptr(out),ptr(r['pulse']))
 assert rc==0 and not e.data.warning.number.any(),rc
 return out[:8],out[8:].reshape(-1,2),e
def grade_force(r,s):
 audit,pre,e=certify_force(r,s);x=r['raw'];n=len(x)
 m=strict.mixed(r,s,e,externalAudit=(audit,pre))
 gate=m['mixedGates'].copy()
 # The force was exactly the registered perturbation as certified above. Apply the full unassisted joint route criteria otherwise.
 gate['safety']=bool(all(v for k,v in m['safety'].items()if k!='noAssist')and m['max20msCtrlDiff']<=.0500001 and m['max5msCtrlDiff']<=.0500001)
 parts={q['tag']:q for q in m['measured']}
 walk=parts.get('cruise');run=parts.get('race');again=parts.get('walkAgain')
 gate['fastWalk']=bool(walk and walk['completed']and walk['sec']>=6 and 1.10<=walk['actual']<=1.4 and walk['flightRatio']==0)
 gate['running']=bool(run and run['completed']and run['sec']>=6 and run['actual']>=1.8 and run['alternating']>=8)
 gate['route']=bool(walk and run and again and sum(q['tag']=='halfTurn' for q in s['events'])>=2 and 'curve0'in parts)
 gate['backToWalk']=bool(again and again['completed'] and again['flightRatio']==0 and .96<=again['actual']<=1.4)
 gate['fromZero']=bool(m['expandedGap']['sinceResetMm']>=0 and min(m['prefixGap'],m['initialGap'])>=0 and not x[:,[6,14]].any())
 slip=np.maximum(pre,np.maximum(x[:,2:4],x[:,10:12])).max(1);end=s['end']
 def window(t):
  z=[q for q in m['flights']if t<=q['a']and q['b']<=t+200 and q['land']is not None and q['land']<t+200]
  k=sequence(z);v=x[t:t+200,25].mean();lat=np.abs(x[t:t+200,23]).max();sk=slip[t:t+200].max()
  return k,v,lat,sk,bool(k>=3 and abs(v-run['want'])<=.04 and lat<=.24 and sk<.25)
 late=(0,None,None,None,False);first=None
 if run and run['b']>=end+600 and n>=end+600:
  late=window(end+400);first=next((j*5 for j in range(0,401,4)if window(end+j)[-1]),None)
 resumed=bool(gate['safety'] and m['turnOK']and gate['stop']and late[4])
 gate['recovery']=resumed
 m['forceGates']=gate;m['accepted']=all(gate.values())
 m['late']=late;m['settled']=first;m['resumed']=resumed;m['forceFailures']=[k for k,v in gate.items()if not v]
 return m,pre
def force_record(job,track=False):
 group,i,l,level,kind,name=job
 s,c,seed,h,pulse=waves(group,i,l,level,kind)
 r=rollforce(policy(name),s,c,seed,h,pulse,track)
 m,pre=grade_force(r,s)
 x=r['raw'];sl=np.maximum(pre,np.maximum(x[:,2:4],x[:,10:12])).max(1)
 a=s['begin'];b=s['end']
 out=dict(group=group,index=i,side='L'if l>0 else 'R',direction=kind,meanN=level,peakN=np.linalg.norm(pulse,axis=1).max(),Ns=np.linalg.norm(pulse[:len(x)].sum(0))*.005,
  model=name,state=h,request=ahash(c),schedule=ahash(pulse),raw=ahash(x),control=ahash(x[:,181:225]),start=a,stop=b,completed=bool(m['safety']['full']),passed=m['accepted'],resumed=m['resumed'],stopped=m.get('stopped',False),
  why='|'.join(m['forceFailures']),slip=sl.max(),earlySlip=sl[a:min(len(x),b+300)].max(initial=0.),lateSlip=m['late'][3],lateSpeed=m['late'][1],lateSide=m['late'][2],lateAlt=m['late'][0],firstRecoveryMs=m['settled'],gapMM=m['expandedGap']['sinceResetMm'],clearanceMM=1000*m.get('minClear',0.),steps=len(x),target=len(c)*4,wall=r['wall'],loadDelta=m['audit'][5],slipDelta=m['audit'][6])
 return out,r,s,m
def forceone(job):return force_record(job)[0]
def forcetest(group,tags,amps,workers,n):
 jobs=[(group,i,l,level,'side',tag)for i in range(n) for l in (1,-1) for level in amps for tag in tags]
 t=time.time()
 with cf.ProcessPoolExecutor(workers)as pool:
  rows=[]
  for i,z in enumerate(pool.map(forceone,jobs,buffersize=workers*3)):
   rows.append(z)
   if i%16==15:print(i+1,round(time.time()-t,1),flush=True)
 for tag in tags:
  for lev in amps:
   z=[u for u in rows if u['model']==tag and u['meanN']==lev]
   print(tag,lev,sum(u['passed']for u in z),sum(u['resumed']for u in z),Counter(a for u in z for a in u['why'].split('|')if a),flush=True)
 dump('fit/press_'+tags[-1]+'.json',rows)
if __name__=='__main__':
 if 'dev'in sys.argv:forcetest(V,['L3',sys.argv[2]],[15,28],int(sys.argv[3]),int(sys.argv[4]))
 if 'one'in sys.argv:
  for force in [0.,15.,28.]:
   z=force_record((F,2,-1,force,'side','L3'))
   print(force,z[0]['why'],z[0]['slip'],z[0]['resumed'],z[0]['passed'],flush=True)
