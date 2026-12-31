from relay5 import *
@lru_cache(None)
def register_families():
 more=read('docs/extra_roots.json')
 # Additional experiments are standalone, append two new in-process families. Files are never edited.
 for k,v in more.items():
  assert k not in groups4()
  groups4()[k]=v;common.groups[k]=v['seeds']
 return more
def newposes():
 used=set()
 for p in [H/'docs/public_reset_sha.json',Path('E:/Aether_Archive/Night01_20261230/docs/public_reset_sha.json'),common.OLD/'docs/final_fingerprints.json']:
  for v in read(p).values():used.update(v.values())
 for f in ['docs/clean.json','docs/added.json']:
  for v in read(H/f)['hashes'].values():used.update(v.values())
 for f in ['origin/plan.json','frequency/reg.json','replication/reg.json','stride/plan.json','models/Scull/PostureFit.json','models/Scull/PostureCheck.json','history_check/manifest.json']:
  used.update(read(H/f)['q0'].values())
 used.update(read(G/'eval/CompactTest_plan.json')['q0'].values())
 for fam,v in read(L/'roots.json').items():used.update(v['q0'].values())
 e=world();data={}
 for z in groups4().values():used.update(z['q0'].values())
 for group in ('RecallConfirm','UserRun'):
  j=0;states={};seeds={};margin=[]
  while len(states)<16:
   a=[];seq=[]
   for i in range(j,j+512):
    seed=int.from_bytes(hashlib.sha256(f'Aether L5 confirm after equal tuning 20261231 zero margin {group} {i}'.encode()).digest()[:7],'little')
    g=np.random.default_rng(seed+77777);q=e.native.idle_qpos.copy()
    q[7:]+=g.uniform(-.015,.015,44);q[4]+=.5*g.uniform(-.01,.01);q[6]+=.5*g.uniform(-.01,.01);q[3:7]/=np.linalg.norm(q[3:7])
    a.append(q);seq.append(seed)
   x=np.array(a)
   gap=np.minimum(ms.gaps(x,e)[:,:9].min(1),ms.fullgap(x,e)[0])
   for q,v,seed in zip(a,gap,seq):
    j+=1
    if v<0:continue
    h=ahash(q);assert h not in used
    k=group+f'{len(states):03d}';e.reset(dict(seed=seed))
    assert np.array_equal(q,e.data.qpos)and not e.data.qvel.any()
    states[k]=h;seeds[k]=seed;used.add(h);margin.append(v*1000)
    if len(states)==16:break
  data[group]=dict(q0=states,seeds=seeds,gapMM=margin,examined=j)
  print(group,j,flush=True)
 return data

def drive_other(tag,family,i,l,kind,agent=None,practice=None,n=24,track=False,trajectory=None):
 assert family in ('RecallConfirm','UserRun') and practice is None
 register_families()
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
 plan=plan5(family,i,kind,n) if trajectory is None else np.ascontiguousarray(trajectory,dtype=np.float64)
 assert len(plan)==n and (trajectory is None or family=="UserRun")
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

if __name__=='__main__':
 assert not Path('docs/extra_roots.json').exists()
 dump('docs/extra_roots.json',newposes())
 print('registered',sha('docs/extra_roots.json'))
