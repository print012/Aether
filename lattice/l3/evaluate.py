"""One frozen checkpoint per arm, paired by seed AND the exact external request, no test-time action search."""
from engine import *
import csv,random
from collections import Counter,defaultdict
from export import load
from buildhour import gemlib
from functools import lru_cache
FOLDER=D/'results'
REG=D/'frozen.json'
VER=['Harbor','Gemini','Lattice','ReedS']
def pins():
 deps=['LOCK.md','base.py','engine.py','evaluate.py','missions.py','criteria.py','buildhour.py','export.py','reduce.py','tensor.py','surrogate.py','host.c','phase.json','registration.json',lib('host'),G/'src/actorCompact.c',G/'src/compact_obs.h',common.OLD/'docs/final_fingerprints.json',H/'common.py',H/'bodygaps.c',H/'distance.c',H/'trial.py',H/'independent.py',H/'history_check/manifest.json']
 for name in VER[2:]+['Static']:
  p=D/'models'/(name+'.json');q=read(p)
  deps.extend([p,D/q['src'],D/q['weight'],D/q['controller']])
 res=read('registration.json')['pins'].copy()
 for k,v in res.items():assert sha(k)==v,k
 res.update({str(Path(p).resolve()):sha(p) for p in deps})
 return res
def freeze():
 assert not REG.exists()
 roles=[(*u,tag)for u in tasks()for tag in VER]
 roles.extend([(*u,'Static') for u in tasks()])
 assert plan()==read('blind_inputs.json')['inputs']
 extra=read('models/Static.json');q=read('models/Lattice.json')
 assert extra['sourceSHA']==q['sourceSHA']
 with np.load(extra['weight'])as a,np.load(q['weight'])as b:
  for k in a.files:
   if k!='P':assert np.array_equal(a[k],b[k])
   else:assert np.array_equal(a[k][:384],b[k][:384])and np.array_equal(a[k][400:],b[k][400:])and not a[k][384:400].any()
 dump(REG,dict(pins=pins(),runs=roles,utc=time.time(),rows=len(roles),principals=VER,ablation='Static disables only adaptive pace modulation in P[384:400].',world=MODEL_SHA,step=.005))
 print('LOCKED',sha(REG),len(roles),flush=True)
def verify():
 p=read(REG)
 for k,v in p['pins'].items():assert sha(k)==v,k
 assert plan()==read('blind_inputs.json')['inputs']
 return p
@lru_cache(None)
def policy(name):
 z=select(name);z.identity=sha(z.file);return z
def record(job,dev=False):
 arm,i,l,name=job
 group=V if dev else B
 s,c,seed,h=case(arm,group,i,l);net=policy(name);r=net.emit(s,c,seed,h,benchmark=True);r['weightSHA']=net.identity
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
 return out,r,s,m
def jobname(j):
 return '%s_%02d_%s_%s'%(j[0],j[1],'L'if j[2]>0 else 'R',j[3])
def row(job):
 p=FOLDER/'partial'/(jobname(job)+'.json')
 if p.exists():return read(p)
 q,r,s,m=record(job)
 dump(p,q);return q
def csvout(p,rows):
 with open(p,'w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def final(rows,wall):
 parts=defaultdict(list)
 for r in rows:parts[(r['arm'],r['model'])].append(r)
 summaries=[]
 for (arm,model),a in parts.items():
  assert len(a)==32
  def vals(name):return [x[name]for x in a if x.get(name)is not None]
  def mean(k):return np.mean(vals(k))if vals(k) else None
  u=dict(arm=arm,model=model,n=len(a),completed=sum(vals('completed')),passed=sum(vals('passed')),both=sum(a[j]['passed']and a[j+1]['passed'] for j in range(0,len(a),2)),passed200=sum(x['passed'] and (x['race']or 0)>=2 for x in a),stop=sum(vals('stopped')),fromReset=sum(vals('fromReset')),mixed=sum(vals('mixed')),slipFailures=sum(v>=.25 for v in vals('slip')),raceCount=len(vals('race')),maxSlip=max(vals('slip')),steps=sum(vals('steps')),maxControlDiff=max(vals('slew')))
  u.update({k:mean(k)for k in ['slip','impact','knee','penMM','race','cruise','raceSlip','hip','armFoot','comMM','meanInfUs','rmsVelocity','stopDelay','tempoRMSE']})
  summaries.append(u);print(arm,model,u['passed'],u['completed'],round(u['slip'],5),flush=True)
 pairs=defaultdict(list)
 for z in rows:pairs[z['arm'],z['index'],z['side']].append(z)
 assert len(pairs)==256
 for k,rs in pairs.items():
  assert len(rs)==(5 if k[0]=='Tempo'else 4)
  assert len(set((v['request'],v['state'],v['goalSteps'])for v in rs))==1
 report=dict(wall=wall,count=len(rows),nTasks=len(pairs),steps=sum(u['steps']for u in rows),verified=sum(z['reintegration']for z in rows),maxSlipDelta=max(u['dSlip']for u in rows),maxLoadDelta=max(u['dLoad']for u in rows),rows=summaries,manifest=sha(REG),utc=time.time())
 csvout(FOLDER/'trials.csv',rows);csvout(FOLDER/'scores.csv',summaries)
 dump(FOLDER/'summary.json',report)
 print('COMPLETE',len(rows),round(wall,1),flush=True)
def run(jobs=14):
 p=verify();(FOLDER/'partial').mkdir(exist_ok=True)
 start=time.time();order=p['runs'].copy();random.Random(918375).shuffle(order)
 with cf.ProcessPoolExecutor(jobs)as pool:
  for j,z in enumerate(pool.map(row,order,buffersize=3*jobs)):
   if (j+1)%24==0 or not j:print('verified',j+1,len(order),'wall',round(time.time()-start,2),flush=True)
 rows=[read(FOLDER/'partial'/(jobname(j)+'.json'))for j in p['runs']]
 final(rows,time.time()-start)
if __name__=='__main__':
 if 'freeze'in sys.argv:freeze()
 if 'run'in sys.argv:run(int(sys.argv[1]))
 if 'dev'in sys.argv:
  for v in ['Harbor','Gemini','Wave','Reed']:
   for a in ('Main','Dash','Hard','Tempo'):
    out=record((a,0,1,v),True)[0];print(a,v,out['passed'],out['why'],out['slip'],out['meanInfUs'],flush=True)
