from additional5 import *
from match5 import *
from fair5 import grid
from analysis4 import savecsv,average,val,pairtest,joined
from pathlib import Path
CF='RecallConfirm'
FILE=D/'results/confirm.jsonl'
def arms5():
 return ['Split','JointTuned','Wrong','Few']+(['Joint']if sha(file5('JointTuned'))!=sha(file5('Joint'))else [])
def plan():
 register_families()
 plans=[]
 for kind,n in NMARK.items():
  for i in range(16):
   for l in (1,-1):
    s,c,seed,h,e=begin5(CF,i,l,kind)
    path=plan5(CF,i,kind,n)
    plans.append(dict(kind=kind,i=i,l=l,body=h,request=ahash(c),path=ahash(path)))
 return plans
def launch():
 assert not Path('confirm.lock.json').exists()
 verify4();verify5()
 files=['docs/CONFIRM.md','additional5.py','fair5.py','confirm5.py','docs/extra_roots.json','results/equal_selection.json','models/L5_JointTuned.npz','motor.lock.json','recall.lock.json']
 index=read('results/equal_selection.json')
 for tag,key in [('separate','Split'),('joint','JointTuned')]:
  pick=grid(tag)[index[tag][0]['config']]
  for k,v in learned(key).items():assert np.array_equal(v,pick[k])
 dump('confirm.lock.json',dict(utc=time.time(),pins={p:sha(p) for p in files},methods=arms5(),plan=plan(),index=index['joint'][0]['config']))
 print('confirmation registered',sha('confirm.lock.json'),arms5(),flush=True)
def check():
 verify4();verify5()
 locked=read('confirm.lock.json')
 assert locked['plan']==plan() and locked['methods']==arms5()
 for k,v in locked['pins'].items():assert sha(k)==v
 return locked
def operate(job):
 kind,i,l,tag=job
 def agent(x,s,t):return recall5(x,memo(tag))
 r,s,z=drive_other(TAG,CF,i,l,kind,agent=agent,n=NMARK[kind]);q,m=score5(r,s,z,kind,tag)
 err=[v['errorMM']for v in m['targets5']]
 q.update(weight=sha(file5(tag)),entries=ahash(np.asarray(err,'d')),nObserved=len(err))
 return q
def alltrials():
 order=[[v['kind'],v['i'],v['l'],tag] for v in plan()for tag in arms5()]
 random.Random(218056).shuffle(order)
 return order
def summarize(rows):
 methods=arms5()
 assert len(rows)==len(methods)*96
 table=[];stats=[]
 for kind in [*NMARK,'all']:
  u=[v for v in rows if kind=='all'or v['kind']==kind]
  for tag in methods:
   a=[p for p in u if p['agent']==tag]
   tab=dict(task=kind,agent=tag,N=len(a),passed=val(a,'passed'),motion=val(a,'motion'),complete=val(a,'completed'),allHits=val(a,'allHits'),hits=val(a,'hits'),targets=val(a,'targets'),observed=val(a,'nObserved'),error=np.average([v['meanMM']or 0 for v in a],weights=[v['nObserved']for v in a]),steps=val(a,'stepCount'))
   table.append(tab)
   print(kind,tag,tab['passed'],tab['allHits'],tab['hits'],round(tab['error'],3),flush=True)
   if tag!='Split':
    pairs=joined([p for p in u if p['agent']=='Split'],a,['uid'])
    for y,x in pairs:
     assert (x['q0'],x['prefix'],x['goal'],x['plan'])==(y['q0'],y['prefix'],y['goal'],y['plan'])
    stats.append(dict(kind=kind,reference=tag,**pairtest(pairs,'passed',['index'])))
 return dict(summary=table,pairs=stats,trials=len(rows),steps=val(rows,'stepCount'),maxSlipDelta=max(x['dSlip']for x in rows),maxLoadDelta=max(x['dLoad']for x in rows),manifest=sha('confirm.lock.json'))
def execute(n,replay=False):
 check();t=time.time()
 order=alltrials()
 done={}
 if FILE.exists():
  with open(FILE,encoding='utf8')as f:
   for line in f:
    a=json.loads(line);done[(a['kind'],a['index'],a['first'],a['agent'])]=a
 jobs=[x for x in order if replay or tuple(x)not in done]
 if replay:assert len(done)==len(order)
 with cf.ProcessPoolExecutor(n)as pool:
  for j,r in enumerate(pool.map(operate,jobs,buffersize=3*n)):
   if replay:
    ref=done[tuple(jobs[j])]
    for k,v in r.items():
     if k not in ('wall','decisionUs'):assert ref[k]==v,(jobs[j],k,v,ref[k])
   else:
    with open(FILE,'a',encoding='utf8')as f:f.write(json.dumps(r,default=lambda z:z.tolist(),allow_nan=False,separators=(',',':'))+'\n')
    done[tuple(jobs[j])]=r
   if j%24==23:print(j+1,len(jobs),round(time.time()-t,1),flush=True)
 rows=[done[tuple(j)]for j in order]
 q=summarize(rows);q.update(sha=sha(FILE),elapsed=time.time()-t,workers=n,fresh=len(jobs))
 if not replay:
  savecsv('confirm_trials.csv',rows);dump('results/confirm.json',q)
 elif 'log'in sys.argv:dump('results/confirm_repeat.json',dict(verified=len(rows),steps=q['steps'],seconds=q['elapsed'],sha=q['sha']))
 print('supplementary exact',len(rows),q['steps'],flush=True)
if __name__=='__main__':
 if 'lock'in sys.argv:launch()
 if 'evaluate'in sys.argv:execute(int(sys.argv[1]))
 if 'replay'in sys.argv:execute(int(sys.argv[1]),True)
