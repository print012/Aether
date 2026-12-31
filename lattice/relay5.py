"""L5 task adapter, separate from the fixed-intent motor and pressure benchmarks.
Each decision can change only the next 2D intent. Every physics step is driven exactly once.
"""
from live4 import *
observer=read('docs/reader5.json');qpath=D/observer['path']
assert sha(qpath)==observer['binary']and sha(qpath.with_suffix('.c'))==observer['source']
reader5=ct.CDLL(str(qpath))
@lru_cache(None)
def l5mask(x):return np.triu_indices(x)
def rot(a):
 c=np.cos(a);s=np.sin(a);return np.array([[c,s],[-s,c]])
def angle(x):return (x+np.pi)%(2*np.pi)-np.pi
def foot(s,leg):
 k=12+2*int(leg<0)
 return s[k:k+2]
def local5(s,point):
 leg=-int(s[0]);return (rot(s[4]).T@(point-foot(s,-leg)))*[leg,1.]
def state5(s):
 leg=-int(s[0]);w=rot(s[4]).T*np.array([[leg],[1.]])
 center=foot(s,-leg)
 return np.r_[s[7],s[5],s[8]*leg,s[9]*leg,s[10],s[11]*leg,w@(s[16:18]-center),w@s[22:24],s[18],angle(s[19]-s[4])*leg,s[20]*leg,s[21],s[24]*leg,s[25+int(leg==1)]/441.,angle(s[27+int(leg==1)]-s[4])*leg,w@(foot(s,leg)-center),w@(s[29:31]-center)]
def plan5(group,i,variant,n=24,strength=1.):
 # Command-space descriptions; lengths and signed curvature combined only for test courses.
 seed=int.from_bytes(hashlib.sha256(f'Aether L5 two factors 20261231 {variant} {group} {i}'.encode()).digest()[:7],'little')
 r=np.random.default_rng(seed).uniform;t=np.arange(n)
 dist=.170+strength*(.009*np.sin(2*np.pi*t/r(6,10)+r(0,6.28))+r(-.004,.004,n))
 theta=strength*(.122*np.sin(2*np.pi*t/r(7.,13.)+r(0,6.28))+r(-.018,.018,n))
 return np.column_stack((dist,theta))
def place5(s,plan):
 leg=-s[0];h=s[4]
 origin=foot(s,-leg)+rot(h)@np.array([leg*.057,0.])
 points=[]
 for j,(rho,turn) in enumerate(plan):
  sign=leg*(-1)**j
  v=turn*leg
  origin=origin+rot(h+v*.5)@np.array([0.,rho])
  h+=v
  points.append(origin+rot(h)@np.array([.057*sign,0.]))
 return np.array(points)
def cast5(s,v,omega):
 v=np.clip(v,.195,.327);y=s[5];gain=1.22 if v>=y else .7767277488428044
 return np.array([y+(v-y)/(1.+.91*gain),np.clip(omega,-.399,.399)],'d')
def geometry(x):
 x=np.array(x);a=x[...,0]-.114;z=x[...,1]
 phi=np.arctan2(a,z);d=np.hypot(a,z)+.114*np.sin(phi)
 v=(43.29-np.sqrt(np.maximum(0.,43.29**2-4*37*d/.02)))/(2*37)
 rate=2*phi/((43.29-37*np.clip(v,.195,.327))*.02)
 return np.stack([v,rate],axis=-1)
def begin5(group,i,leg,kind='Relay'):
 arm={'Relay':'Main','Cascade':'Tempo','Rush':'Dash','Quiet':'Main'}[kind]
 s,c,seed,h=case(arm,group,i,leg)
 if kind=='Quiet':
  delay=121+i%13;prefix=[dict(tag='rest',start=0,end=delay,speed=0.,rate=0.,ramp=False)]
  return s,np.zeros((delay,2)),seed,h,prefix
 last=next(j for j,q in enumerate(s['events'])if q['tag']=='extend')
 prefix=s['events'][:last+1]
 return s,c[:prefix[-1]['end']],seed,h,prefix
def drive5(tag,family,i,l,kind,agent=None,practice=None,n=24,track=False):
 assert family in EX+(MB,) and (practice is None or family in (MEM,MW))
 assert not (practice is not None and agent is not None)
 source,opening,seed,h,events=begin5(family,i,l,kind)
 model=policy(tag);e,b,scratch=model.get();e.reset(dict(seed=int(seed)));m,d=e.model,e.data
 assert model.nst==reader5.size5() and model_sha(m)==MODEL_SHA and not d.time and not d.qvel.any()and not d.xfrc_applied.any()and not d.qfrc_applied.any() and not e.native.events
 q=d.qpos.copy();assert ahash(q)==h
 # Enough headroom for 38-tick swings, warm-up, departure and an unchanged 5.8 s park.
 cap=len(opening)+(n+18)*54+450
 raw=np.empty((4*cap,272));cmd=np.empty((cap,2));l2=np.empty((cap,16));tim=np.zeros((cap,2))
 trace=np.empty((cap*4,88))if track and tag!='L3'else None
 if tag=='L3':
  st=np.zeros(model.nst,'u1');model.impl.start_micro(ptr(st),int(l));fun=model.net
 else:
  st=np.zeros(model.relay.pairsize(),'u1')
  model.relay.begin4(ptr(st),ptr(b),int(l),model.net,model.impl.start_micro,model.impl.gate,ptr(model.l4),None,ptr(trace)if trace is not None else None,88)
  fun=model.relay.paired
 k=0;stop=-1;total=0;pre=[];post=[];actions=[];commands=[];durations=[];marks=None;prefixSHA=None
 cmd[:len(opening)]=opening
 plan=plan5(family,i,kind,n) if practice is None else None
 start=time.perf_counter()
 def sense():
  y=np.empty(34);reader5.sample5(ptr(m),ptr(d),ptr(st),ptr(y));return y
 def feed(n):
  nonlocal total,k,stop
  assert n>0 and k+n<=cap and stop==-1
  size=HOST.simulate(ptr(m),ptr(d),ptr(scratch),ptr(st),ptr(b),ptr(model.P),ptr(model.w),None,ptr(cmd[k:]),n*4,fun,trial.reader.measure,ptr(raw[4*k:]),ptr(l2[k:]),ptr(tim[k:]),m.site('skin_hand_l').id,m.site('skin_hand_r').id,0,None)
  total+=abs(size)
  if size<0:stop=total-1
  k=(total+3)//4;return sense()
 def step(tagc,u,period=0):
  nonlocal k
  if stop>=0:return None
  j=k
  if period:
   cmd[k:k+period]=u;obs=feed(period)
  else:
   cmd[k]=u;obs=feed(1)
   if stop<0:
    ext=int(obs[3]-obs[2]);assert 0<=ext<56,(u,ext,obs[0:4])
    if ext>0:cmd[k:k+ext]=u;obs=feed(ext)
    if stop<0:assert obs[2]==obs[3] and obs[33]==total
  events.append(dict(tag=tagc,start=j,end=k,speed=float(u[0]),rate=float(u[1]),ramp=False))
  return obs
 s=feed(len(opening))
 if stop<0:
  if kind=='Quiet':
   for j in range(8):
    if stop>=0:break
    s=step('approach',[.222,0.]if j<5 else cast5(s,.244,0.))
   if stop<0:events=events[:1]+[dict(events[1],tag='start',end=events[5]['end'])]+events[6:]
  else:
   s=step('settle',[s[7],0.])
   for _ in range(2):
    if stop<0:s=step('approach',cast5(s,.244,0.))
 if stop<0:
  prefixSHA=ahash(raw[:total])
  anchor=s.copy()
  if practice is None:marks=place5(s,plan)
  for j in range(n):
   if stop>=0:break
   t0=time.perf_counter()
   if practice is not None:u=np.asarray(practice[j],'d')
   else:
    x=np.r_[local5(s,marks[j]),state5(s)]
    v=geometry(x) if agent is None else agent(x,s,j)
    u=np.clip([v[0],v[1]*-s[0]],[.195,-.397],[.327,.397])
   request=cast5(s,*u);durations.append((time.perf_counter()-t0)*1e6)
   actions.append(u);commands.append(request)
   pre.append(s);s=step('mark',request);post.append(s)
  for j in range(5):
   if stop>=0:break
   s=step('depart',cast5(s,.226,0.))
 if stop<0:step('stop',[0.,0.],290)
 elapsed=time.perf_counter()-start
 if stop>=0:
  # Preserve failure and requested park, do not append physical motion.
  if total<4*len(opening):k=len(opening)
  if events[-1]['tag']!='stop':
   cmd[k:k+290]=0.;events.append(dict(tag='stop',start=k,end=k+290,speed=0.,rate=0.,ramp=False));k+=290
 c=cmd[:k];kind0='marks'if kind=='Quiet'else 'relayMarks'
 uid=f'{kind}_{family}{i:03d}_'+('L'if l>0 else 'R')
 spec=dict(source,scenario=kind0,events=events,ticks=len(c),intentSHA=ahash(c),uid=uid)
 x=raw[:total];rows=(total+3)//4;ctrl=x[np.minimum(np.arange(3,rows*4,4),total-1),181:225].copy()
 r=dict(raw=x,ctrl=ctrl,timingUs=tim[:rows],l2=l2[:rows],first=l,root=source['root'],q0=q,q0SHA=h,modelSHA=MODEL_SHA,interface='holdThen200',seed=int(seed),command=c,wall=elapsed,terminal=stop,weightSHA=L3HASH)
 r['uses']=0 if tag=='L3'else model.relay.usecount(ptr(st))
 if trace is not None:r['signals']=trace[:total]
 note=dict(prefix=prefixSHA,plan=plan,targets=marks,pre=np.array(pre),post=np.array(post),actions=np.array(actions),issued=np.array(commands),us=np.array(durations),n=n)
 return r,spec,note
def learnrows(r,ns):
 rows=[];u=[];x=r['raw']
 for s,t,a in zip(ns['pre'],ns['post'],ns['actions']):
  if t[2]!=t[3] or t[33]>len(x):continue
  assert t[0]==-s[0]
  side=int(t[0]<0);v=foot(t,t[0])
  assert np.allclose(v,x[int(t[33])-2,29+3*side:32+3*side:2],rtol=0,atol=1e-12)
  rows.append(np.r_[local5(s,v),state5(s)]);u.append([a[0],-s[0]*a[1]])
 return np.asarray(rows),np.asarray(u)
def score5(r,s,note,kind,agentname):
 m=strict.mixed(r,s,world());x=r['raw'];n=note['n']
 marks=[z for z in s['events']if z['tag']=='mark']
 outcomes=[];hits=0;errors=[]
 for j,(st,post,ev)in enumerate(zip(note['pre'],note['post'],marks)):
  t=ev['end']*4-1
  if t>=len(x) or t==r['terminal']:break
  i=int(post[0]<0)
  assert post[0]==-st[0] and (j==0 or note['post'][j-1,0]==-post[0])
  assert np.max(abs(x[t-1,29+3*i:32+3*i:2]-foot(post,post[0])))<1e-12
  assert np.array_equal(x[4*ev['start']-2,29:35].reshape(2,3)[:,::2].reshape(-1),st[12:16])
  mpoint=note['targets'][j];act=x[t,29+3*i:32+3*i:2]
  lift=next((p for p in m['steps']if p['cycle']==int(post[1])and p['side']=='LR'[i]),None)
  f=x[t,[i,8+i]].min();loaded=bool(f>=30 and lift is not None and lift['land']<=t)
  err=np.linalg.norm(act-mpoint)*1000;errors.append(err)
  ok=bool(loaded and err<=5.);hits+=int(ok)
  outcomes.append(dict(j=j,t=t,side='LR'[i],target=mpoint,actual=act,errorMM=err,loaded=loaded,minForce=f,hit=ok))
 tempo=criteria.pacing(m,x,r['command'],r['command'],s)if kind=='Cascade'else None
 motion=bool(m['fromReset'] and (not tempo or tempo['track']))
 passed=motion and hits==n
 why=list(m['mixedFailures'])
 if m['mixed']and not m['fromReset']:why.append('fromZero')
 if tempo and not tempo['track']:why.append('tracking')
 if hits<n:why.append('targets')
 q=dict(uid=s['uid'],agent=agentname,kind=kind,family=s['group'],first=s['first'],index=int(s['root'][-3:]),targets=n,hits=hits,allHits=hits==n,loaded=sum(p['loaded']for p in outcomes),meanMM=np.mean(errors)if errors else None,maxMM=max(errors,default=None),motion=motion,passed=passed,completed=m['safety']['full'],stopped=m.get('stopped',False),mixed=m['mixed'],fromReset=m['fromReset'],why='|'.join(why),travel=m['targetLength'],race=m.get('raceV'),slip=m['slipAll'],clearMM=m.get('minClear',0)*1e3,stepCount=len(x),wall=r['wall'],decisionUs=note['us'].sum(),seed=str(r['seed']),q0=r['q0SHA'],prefix=note['prefix'],plan=ahash(note['plan']),goal=ahash(note['targets']) if note['targets']is not None else None,request=ahash(r['command']),raw=ahash(x),control=ahash(x[:,181:225]),dLoad=m['audit'][5],dSlip=m['audit'][6])
 m.update(targets5=outcomes,pacing5=tempo,accepted=passed)
 return q,m
if __name__=='__main__':
 for kind in ['Quiet','Relay','Cascade']:
  r,s,n=drive5(sys.argv[1],MV,1,-1,kind)
  q,m=score5(r,s,n,kind,'Geometry')
  print(kind,q['passed'],q['motion'],q['hits'],q['meanMM'],q['maxMM'],q['stepCount'],q['why'],flush=True)
  raw=policy(sys.argv[1]).emit(s,r['command'],r['seed'],r['q0SHA'])
  assert ahash(raw['raw'])==q['raw']
  print('same observations, replay exact',flush=True)
