from match5 import *
from stress4 import TURB,certify_force,sequence
from additional5 import register_families
from analysis4 import savecsv,joined,pairtest
BR='RecoveryField'
def schedule(out,s,i,l,amp):
 a=next(q['start']*4 for q in s['events']if q['tag']=='race')
 # Two equal and opposite displacements of momentum, no direct sensor.
 t0=a+265+(41*i)%104;t1=a+518+(29*i)%104
 sign=l*(1-2*(i%2))
 for t,direction in [(t0,sign),(t1,-sign)]:
  out[t:t+16,0]=direction*amp*(1.-np.cos(2*np.pi*(.5+np.arange(16))/16))
 return [t0,t1]
@lru_cache(None)
def register_bridge():
 register_families()
 z=read('docs/field_roots.json')[BR]
 groups4()[BR]=z;common.groups[BR]=z['seeds']
 return z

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
 for group in ('RecoveryField',):
  j=0;states={};seeds={};margin=[]
  while len(states)<16:
   a=[];seq=[]
   for i in range(j,j+512):
    seed=int.from_bytes(hashlib.sha256(f'Aether L5 follow-up combined 20261231 zero margin {group} {i}'.encode()).digest()[:7],'little')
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

def drive_bridge(tag,family,i,l,kind,agent=None,practice=None,n=24,track=False,targets=None,amp=15):
 assert family in ('RecoveryField',MV) and practice is None and kind=='Relay'
 if family=='RecoveryField':register_bridge()
 assert not (practice is not None and agent is not None)
 source,opening,seed,h,events=begin5(family,i,l,kind)
 model=policy(tag);e,b,scratch=model.get();e.reset(dict(seed=int(seed)));m,d=e.model,e.data
 assert model.nst==reader5.size5() and model_sha(m)==MODEL_SHA and not d.time and not d.qvel.any()and not d.xfrc_applied.any()and not d.qfrc_applied.any() and not e.native.events
 q=d.qpos.copy();assert ahash(q)==h
 # Enough headroom for 38-tick swings, warm-up, departure and an unchanged 5.8 s park.
 cap=len(opening)+(n+18)*54+450
 wind=np.zeros((4*cap,3));times=schedule(wind,source,i,l,amp)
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
  size=TURB.simulate(ptr(m),ptr(d),ptr(scratch),ptr(st),ptr(b),ptr(model.P),ptr(model.w),None,ptr(cmd[k:]),n*4,fun,trial.reader.measure,ptr(raw[4*k:]),ptr(l2[k:]),ptr(tim[k:]),m.site('skin_hand_l').id,m.site('skin_hand_r').id,0,None,ptr(wind[4*k:]))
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
  if practice is None:marks=place5(s,plan)if targets is None else targets.copy()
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
 r['pulse']=wind[:4*k].copy();spec.update(pulseSHA=ahash(r['pulse']),times=times,amp=amp,begin=times[0],end=times[-1]+16)
 if trace is not None:r['signals']=trace[:total]
 note=dict(prefix=prefixSHA,plan=plan,targets=marks,pre=np.array(pre),post=np.array(post),actions=np.array(actions),issued=np.array(commands),us=np.array(durations),n=n)
 return r,spec,note

def score_bridge(r,s,note,kind,agentname):
 m=combined_score(r,s);x=r['raw'];n=note['n']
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


def combined_score(r,s):
 audit,pre,e=certify_force(r,s)
 xx=np.zeros_like(r['pulse']);ts=schedule(xx,s,int(s['root'][-3:]),s['first'],s['amp'])
 assert np.array_equal(xx,r['pulse']) and ts==s['times']
 m=strict.mixed(r,dict(s,scenario='stress'),e,externalAudit=(audit,pre))
 x=r['raw'];n=len(x)
 valid=all(v for k,v in m['safety'].items()if k!='noAssist')and m['max20msCtrlDiff']<=.0500001 and m['max5msCtrlDiff']<=.0500001
 gate=m['mixedGates'].copy();gate['safety']=bool(valid)
 pp={q['tag']:q for q in m['measured']}
 cruise=pp.get('cruise');run=pp.get('race');again=pp.get('walkAgain')
 gate.update(fastWalk=bool(cruise and cruise['completed']and cruise['sec']>=6 and 1.1<=cruise['actual']<=1.4 and cruise['flightRatio']==0),
  running=bool(run and run['completed']and run['actual']>=1.8 and run['sec']>=6 and run['alternating']>=8),
  backToWalk=bool(again and again['completed']and again['flightRatio']==0 and .96<=again['actual']<=1.4),
  route=bool(cruise and run and again and sum(v['tag']=='halfTurn'for v in s['events'])==1))
 t=s['end']+400
 sl=np.maximum(pre,np.maximum(x[:,2:4],x[:,10:12])).max(1)
 ok=bool(run and run['b']>=t+200 and n>=t+200 and sequence([v for v in m['flights']if v['a']>=t and v['b']<=t+200 and v['land']is not None and v['land']<t+200])>=3 and abs(x[t:t+200,25].mean()-run['want'])<=.04 and np.abs(x[t:t+200,23]).max()<=.24 and sl[t:t+200].max()<.25)
 gate['recovery']=ok
 gate['fromZero']=bool(m['expandedGap']['sinceResetMm']>=0 and min(m['prefixGap'],m['initialGap'])>=0 and not x[:,[6,14]].any())
 m.update(mixedGates=gate,mixedFailures=[k for k,v in gate.items()if not v],fromReset=all(gate.values()),mixed=all(v for k,v in gate.items()if k!='fromZero'),recovered=ok,earlyPeak=sl[ts[0]:t+200].max())
 return m
def bridge_record(tag,g,i,l,agent,goal=None,amp=15,track=False):
 model=memo(agent)
 f=lambda x,s,j:recall5(x,model)
 r,s,z=drive_bridge(tag,g,i,l,'Relay',agent=f,targets=goal,amp=amp,track=track)
 q,m=score_bridge(r,s,z,'Relay',agent)
 q.update(actor=tag,schedule=ahash(r['pulse']),pulses=s['times'],strength=amp,recovered=m['recovered'],recoveryPeak=m['earlyPeak'])
 return q,r,s,z,m
def refbody(arg):
 g,i,l=arg
 s,c,seed,h,_=begin5(g,i,l,'Relay')
 r,s,z=drive5('L3',g,i,l,'Relay',agent=None,n=24)if g==MV else drive_bridge('L3',g,i,l,'Relay',agent=None,n=24,amp=0)
 assert z['targets']is not None
 return z['targets'],z['pre'][0],z['prefix'],len(r['raw'])
def preview(arg):
 i,l=arg;goals,s0,_,_=refbody((MV,i,l))
 for_p=[]
 for tag,amp in [('L3',15),('L34',15),('L34',0)]:
  q,r,s,t,m=bridge_record(tag,MV,i,l,'Split',goals,amp)
  a=t['pre'][0];dist=np.linalg.norm(foot(a,a[0])-foot(s0,s0[0]))*1e3
  for_p.append((tag,amp,q['passed'],q['hits'],round(float(q['maxMM']),2),q['why'][:35],round(float(dist),3),round(float(q['slip']),4)))
 return (i,l),for_p
if __name__=='__main__'and 'preview'in sys.argv:
 with cf.ProcessPoolExecutor(12)as pool:
  for a,b in pool.map(preview,[(i,l)for i in range(6)for l in (1,-1)]):print(a,b,flush=True)


COMBOS={'Base':('L3','Damped'),'Memory':('L3','Split'),'Reflex':('L34','Damped'),'Off':('NoSense','Split'),'Scramble':('L34','Wrong'),'Together':('L34','Split')}
def calibrate(pair):
 i,l=pair;register_bridge()
 goal,p0,sig,n=refbody((BR,i,l))
 return dict(i=i,leg=l,state=groups4()[BR]['q0'][BR+f'{i:03d}'],goal=goal.tolist(),bodyReferenceSHA=sig,steps=n,digest=ahash(goal))
def calibrate_all(pool):
 with cf.ProcessPoolExecutor(pool)as p:
  v=list(p.map(calibrate,[(i,l)for i in range(16)for l in (1,-1)]))
 return v
def bridge_jobs():
 return [[i,l,amp,k]for i in range(16)for l in (1,-1)for amp in [15,28]for k in COMBOS]
@lru_cache(None)
def references():
 return {(a['i'],a['leg']):a for a in read('docs/field_calibration.json')}
def seal_link(workers):
 from confirm5 import check
 check()
 assert not Path('bridge.lock.json').exists()
 if not Path('docs/field_roots.json').exists():
  register_families();dump('docs/field_roots.json',newposes())
 register_bridge()
 v=calibrate_all(workers)
 dump('docs/field_calibration.json',v)
 files=['bridge5.py','docs/field_calibration.json','docs/field_roots.json','docs/BRIDGE.md','motor.lock.json','recall.lock.json','confirm.lock.json']
 params=dict(utc=time.time(),pins={k:sha(k)for k in files},roles=COMBOS,samples=bridge_jobs(),calibrationSteps=sum(c['steps']for c in v))
 dump('bridge.lock.json',params)
 print('HELD OUT',len(params['samples']),params['calibrationSteps'],sha('bridge.lock.json'),flush=True)
def bridge_check():
 from confirm5 import check
 check()
 m=read('bridge.lock.json')
 for k,v in m['pins'].items():assert sha(k)==v
 assert m['samples']==bridge_jobs()
 register_bridge()
def run_link(job,track=False):
 i,l,amp,name=job
 ref=references()[i,l]
 actor,strategy=COMBOS[name]
 goal=np.array(ref['goal'],dtype='d');assert ahash(goal)==ref['digest']
 z=bridge_record(actor,BR,i,l,strategy,goal,amp,track)
 q,r,s,n,m=z
 assert q['q0']==ref['state'] and q['goal']==ref['digest'] and q['hits']<=24
 end=s['end'];a,b=s['times']
 q.update(treatment=name,firstPulse=a,secondPulse=b,impulseSHA=ahash(r['pulse'][:end]),prefixCommand=ahash(r['command'][:end]),lattice=L3HASH,reflex=None if actor=='L3'else policy(actor).info['sha'],experience=None if strategy in CFG else sha(file5(strategy)),appliedSteps=r['uses'],swingCount=len(m['flights']),loadPeak=m['quality'].get('race',{}).get('peakBW'))
 return q,r,s,n,m
def act_link(job):
 q,r,s,n,m=run_link(job)
 return dict(job=job,row=q,landings=m['targets5'])
def bridge_key(v):return tuple(v['job'])
def load_link():
 p=D/'results/bridge.jsonl'
 if not p.exists():return {}
 with open(p,encoding='utf8')as f:items=[json.loads(a)for a in f]
 records={bridge_key(r):r for r in items}
 assert len(records)==len(items)
 return records
def summarize_link(data):
 assert len(data)==384
 rows=[data[tuple(j)]['row']for j in bridge_jobs()]
 summary=[];pairs=[]
 for i in range(16):
  for l in (1,-1):
   for level in (15,28):
    z=[data[(i,l,level,name)]['row']for name in COMBOS]
    for col in ('q0','goal','plan','impulseSHA','prefixCommand','firstPulse','secondPulse'):
     assert len(set(v[col]for v in z))==1,(i,l,col)
    assert len(set(r['prefix']for r in z if r['actor']=='L34'))==1
 for level in (15,28):
  block=[r for r in rows if r['strength']==level]
  for name in COMBOS:
   a=[r for r in block if r['treatment']==name]
   z=dict(level=level,condition=name,n=len(a),passed=val(a,'passed'),motion=val(a,'motion'),allHits=val(a,'allHits'),hits=val(a,'hits'),steps=val(a,'stepCount'),recovery=val(a,'recovered'),finished=val(a,'completed'),stopped=val(a,'stopped'),meanMM=average(a,'meanMM'),over=sum(r['slip']>=.25 for r in a),maxSlip=max(r['slip']for r in a))
   summary.append(z)
   print(level,name,z['passed'],z['motion'],z['allHits'],z['hits'],z['over'],flush=True)
   if name!='Together':
    p=joined([r for r in block if r['treatment']=='Together'],a,['index','first'])
    pairs.append(dict(level=level,against=name,**pairtest(p,'passed',['index'])))
 return rows,dict(n=len(rows),steps=val(rows,'stepCount'),cases=64,summary=summary,pairs=pairs,dSlip=max(p['dSlip']for p in rows),dLoad=max(p['dLoad']for p in rows))
def bridge_batch(workers,repeat=False):
 bridge_check();t=time.time();data=load_link()
 if repeat:
  assert calibrate_all(workers)==read('docs/field_calibration.json')
 tasks=[j for j in bridge_jobs()if repeat or tuple(j)not in data]
 with cf.ProcessPoolExecutor(workers)as pool:
  for i,out in enumerate(pool.map(act_link,tasks,buffersize=3*workers)):
   row=json.loads(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
   if repeat:
    old=data[bridge_key(row)]
    assert old['landings']==row['landings']
    for k,v in row['row'].items():
     if k not in ('decisionUs','wall'):assert v==old['row'][k],(i,k)
   else:
    data[bridge_key(row)]=row
    with open('results/bridge.jsonl','a',encoding='utf8')as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
   if i%24==23 or not i:print(i+1,len(tasks),round(time.time()-t,2),flush=True)
 rows,report=summarize_link(data)
 report.update(wall=time.time()-t,workers=workers,ledger=sha('results/bridge.jsonl'),pinned=sha('bridge.lock.json'))
 if not repeat:
  savecsv('bridge_trials.csv',rows);dump('results/bridge.json',report)
 elif 'log'in sys.argv:dump('results/bridge_repeat.json',dict(n=report['n'],steps=report['steps'],wall=report['wall'],ledger=report['ledger'],calibration=True))
 print('verified',report['n'],report['steps'],round(report['wall'],3),flush=True)
if __name__=='__main__' and 'preview'not in sys.argv:
 workers=int(sys.argv[1])
 if 'freeze'in sys.argv:seal_link(workers)
 if 'run'in sys.argv:bridge_batch(workers)
 if 'repeat'in sys.argv:bridge_batch(workers,True)
