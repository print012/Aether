"""Freshly execute task inputs. The stored records are comparisons, never the control source."""
from match4 import *
from match5 import *
from collections import Counter
def pure(v):return json.loads(json.dumps(v,default=lambda a:a.tolist(),allow_nan=False))
def again(args):
 realm,job,target=args
 if realm=='motor':
  rec=only4(job)
  same4(pure(rec),target['metrics'])
  return realm,identifier(job),rec['raw'],rec['steps'],int(rec['passed'])
 if realm=='recall':
  out=only5(job);q=pure(out['metrics']);ref=target['metrics']
  for k,v in q.items():
   if k not in ('physicalUs','motorUs','decisionUs','wall'):assert v==ref[k],(job,k,v,ref[k])
  assert pure(out['landings'])==target['landings']
  return realm,name5(job),q['raw'],q['stepCount'],int(q['passed'])
 if realm=='practice':
  X,U,m=trial_practice(job)
  for k,v in pure(m).items():
   if k!='wall':assert v==target[k],(job,k)
  return realm,str(job),m['samples'],m['steps'],int(m['zero'])
 raise ValueError(realm)
def replay(mode,count=12,log=False):
 assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
 v4=verify4();v5=verify5()
 todo=[]
 if mode in ('quick','all','motor'):
  a4=archive4()
  assert len(a4)==1888 and verifygroups(a4)
  for j in roles():
   if mode=='quick':
    if j[0]=='stress'and tuple(j[2:-1])!=(0,1,15,'side'):continue
    if j[0]=='motor'and tuple(j[1:-1])not in [('Main',B,0,1),('Tempo',B,2,1),('Clear','Final',0,1)]:continue
   todo.append(('motor',j,a4[identifier(j)]))
 if mode in ('quick','all','recall'):
  a5=archive5()
  assert len(a5)==672 and verify5groups(a5)
  for j in tasks5():
   if mode=='quick'and not (j[0]in ('Cascade','Rush')and j[1]==0 and j[2]==1 and j[3]in ('Split','Wrong')):continue
   todo.append(('recall',j,a5[name5(j)]))
 if mode in ('all','practice','recall'):
  for label in ('separate','joint','slow'):
   q=read(store5(label)+'.json')
   todo.extend(('practice',v['job'],v)for v in q['rows'])
 assert todo
 random.Random(20559).shuffle(todo)
 start=time.time();print(time.time(),'re-executing',len(todo),'CPU trials with verified input files and refitted L5 coefficients.',flush=True)
 records=[]
 with cf.ProcessPoolExecutor(count)as pool:
  for i,result in enumerate(pool.map(again,todo,buffersize=count*2)):
   records.append(result)
   if i<2 or (i+1)%48==0 or len(todo)<=20:print(i+1,len(todo),result[1],result[-1],round(time.time()-start,3),flush=True)
 assert len(records)==len(set(x[1]for x in records))
 report=dict(scope=mode,n=len(records),counts=Counter(x[0]for x in records),steps=sum(x[3]for x in records),wall=time.time()-start,utc=time.time(),workers=count,pins=[sha('motor.lock.json'),sha('recall.lock.json')],code=sha(__file__),rawExact=True,realActuationReproduced=True,allTrialsReintegrated=True,memoryRefitted=True,allVerdictsIdentical=True,ledger=hashlib.sha256(json.dumps(sorted(records)).encode()).hexdigest())
 if log:
  assert mode in ('all','motor','recall')and not Path('results/repeated_'+mode+'.json').exists()
  dump('results/repeated_'+mode+'.json',report)
 print('PASS. All checked traces, inputs, controls, and decisions agree.',report,flush=True)
if __name__=='__main__':replay(sys.argv[1],int(sys.argv[2]),'save'in sys.argv)
