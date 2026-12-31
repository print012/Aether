"""Immutable paired trials with a separate registered force schedule."""
from stress4 import *
import random
PRIMARY=['L3','L34'];CONTROL='NoSense'
PRESSURE=[(15,'side'),(28,'side'),(50,'side'),(15,'fore'),(20,'oblique')]
def roles():
 return [['motor',*j,t]for j in formal()for t in PRIMARY]+[['stress',B,i,l,amp,direction,t] for amp,direction in PRESSURE for i in range(16)for l in (1,-1)for t in PRIMARY+[CONTROL]]
def identifier(j):
 if j[0]=='motor':return 'motor_'+key(j[1:-1])+'_'+j[-1]
 _,g,i,l,amp,kind,t=j
 return f'force_{g}_{amp}_{kind}_{i:02d}_'+('L'if l>0 else 'R')+'_'+t
def registered4():
 arr=plan4();assert arr==read('cases4.json')['inputs']
 pulses=[]
 for a,d in PRESSURE:
  for i in range(16):
   for l in (1,-1):
    s,c,seed,h,pulse=waves(B,i,l,a,d)
    pulses.append(dict(group=B,index=i,leg=l,level=a,kind=d,state=h,request=s['intentSHA'],force=s['pulseSHA'],on=s['begin'],off=s['end']))
 return pulses
def pins4():
 assert verify3()==read('lattice.lock.json')['pins']
 allpins=['match4.py','lattice.lock.json','core4.py','build4.py','live4.py','stress4.py','docs/force_binaries.json','docs/PRESSURE.md','docs/PROTOCOL.md','roots4.json','cases4.json',H/'loadcheck.c',H/'gustloop.py',H/'judge.py',H/'oldfield.py',H/'tracks.py',H/'courses.py',H/'proof.py',L/'buildhour.py',L/'base.py',L/'tensor.py',L/'reduce.py',L/'surrogate.py',Path(mj.__file__).parent/'mujoco.dll']
 for u in read('docs/force_binaries.json').values():allpins.extend([u['path'],str(Path(u['path']).with_suffix('.c'))])
 for k in ('L34',CONTROL):
  q=netinfo(k)
  allpins.extend(['models/'+k+'.json',q['source'],q['dll'],q['weights']])
 for p in (D/'src').glob('*'):
  if p.is_file():allpins.append(p.relative_to(D))
 return {str(p):sha(p)for p in allpins}
def lock4():
 assert not (D/'motor.lock.json').exists()
 jobs=roles();assert len(jobs)==1888 and len({identifier(j)for j in jobs})==len(jobs)
 x=network_data(netinfo('L34'))[0];y=network_data(netinfo(CONTROL))[0]
 idx=np.flatnonzero(x!=y)
 assert np.array_equal(idx,[18800,19000]) and (y[idx]==0).all()
 for t in PRIMARY+[CONTROL]:
  net=policy(t);old=frozen();assert np.array_equal(net.w,old.w)and np.array_equal(net.P,old.P)
 plan=registered4()
 dump('motor.lock.json',dict(utc=time.time(),pins=pins4(),jobs=jobs,physical=MODEL_SHA,period=.005,L3=L3HASH,stress=plan,pressureControl='NoSense has identical L4 output weights with only the momentum sensing and recovery activation disabled.'))
 print('SEALED',len(jobs),sha('motor.lock.json'),time.time()-T0)
def verify4():
 r=read('motor.lock.json')
 assert roles()==r['jobs']and r['L3']==sha(WEIGHT) and r['stress']==registered4()
 for p,v in r['pins'].items():assert sha(p)==v,p
 assert verify3()==read('lattice.lock.json')['pins']
 return r
def fresh4(j,signal=False):
 if j[0]=='motor':return record(j[1:],signal)
 return force_record(j[1:],signal)
def only4(j):
 out,r,s,m=fresh4(j)
 if j[0]=='motor' and j[2] in (OLD,'Final')and j[-1]=='L3':
  p=L/'results/partial'/('%s_%02d_%s_Lattice.json'%(j[1],j[3],'L'if j[4]==1 else 'R'))
  old=read(p)
  for k in ['raw','request','control','state','passed','steps','slip','completed','weight']:assert old[k]==out[k],(j,k)
 assert out['steps']>0
 return out
def same4(a,b):
 def norm(x):return {k:v for k,v in x.items()if k not in ('meanInfUs','physicsUs','elapsed','wall')}
 aa=norm(a);bb=norm(b)
 for k,v in aa.items():assert v==bb[k],(k,v,bb[k])
def checkfield(j,x):
 return dict(id=identifier(j),job=j,metrics=x)
def archive4():
 path=D/'results/motor.jsonl'
 data=[]
 if path.exists():
  with open(path,'r',encoding='utf8')as f:
   for line in f:
    q=json.loads(line);assert identifier(q['job'])==q['id'];data.append(q)
 assert len({r['id']for r in data})==len(data)
 return {r['id']:r for r in data}
def verifygroups(ref):
 parts=defaultdict(list)
 for j in roles():
  z=ref[identifier(j)]
  assert z['job']==j
  x=z['metrics']
  parts[tuple(j[:-1])].append(x)
  assert x['model']==j[-1]
  if j[0]=='motor':assert x['weight']==L3HASH and x['reintegration'] and max(x['dLoad'],x['dSlip'])<1.e-8
  else:assert max(x['loadDelta'],x['slipDelta'])<1.e-8
 for k,ls in parts.items():
  assert len(ls)==(2 if k[0]=='motor'else 3)
  assert len(set((v['state'],v['request'],v.get('schedule'),v.get('target'),v.get('goalSteps'))for v in ls))==1
 return True
def evaluate4(count):
 p=verify4();t=time.time();history=archive4()
 jobs=[j for j in roles()if identifier(j)not in history]
 random.Random(10306113).shuffle(jobs)
 # Keep both arms and initial states at the head for early video engineering.
 jobs.sort(key=lambda j:0 if j[0]=='motor'and j[2] in (B,'Final') and j[3] in (0,2,7,12,15)else 1 if j[0]=='stress'and j[2]in (0,4,8)else 2)
 print('paired',len(jobs),'prior',len(history),time.time(),flush=True)
 with open('results/motor.jsonl','a',encoding='utf8')as f,cf.ProcessPoolExecutor(count)as pool:
  for i,v in enumerate(pool.map(only4,jobs,buffersize=count*2)):
   j=jobs[i];x=checkfield(j,v)
   f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'),default=lambda q:q.tolist()if hasattr(q,'tolist')else str(q),allow_nan=False)+'\n')
   if i%4==3:f.flush()
   if i%32==31 or i<2:
    f.flush();print(i+1,len(jobs),identifier(j),round(time.time()-t,2),flush=True)
 data=archive4()
 assert len(data)==len(p['jobs'])and verifygroups(data)
 cost=dict(sha=sha('results/motor.jsonl'),manifest=sha('motor.lock.json'),n=len(data),fresh=len(jobs),wall=time.time()-t,utc=time.time(),workers=count,steps=sum(u['metrics']['steps']for u in data.values()),allAudited=True,paired=864,oldChecked=256)
 dump('results/execution4.json',cost);print('Complete',cost,flush=True)
if __name__=='__main__':
 if 'lock'in sys.argv:lock4()
 if 'run'in sys.argv:evaluate4(int(sys.argv[1]))
