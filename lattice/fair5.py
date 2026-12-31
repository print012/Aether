"""Supplementary matched parameter selection on RecallDev. Reproduce *exactly* the 28 combinations and 24 selection cases used for Split."""
from match5 import *
def trial_data(path):
 with np.load(store5(path)+'.npz')as z:return z['X'],z['U']
def grid(path):
 X,U=trial_data(path)
 out={}
 for form in ['geo','product','combined','squared']:
  for reg in [.00006,.0003,.001,.003,.01,.032,.11]:
   out[form+'_'+str(reg)]=memory_fit(X,U,form,'inverse',reg=reg)[0]
 return out
def ranking(items):
 kset=list(dict.fromkeys([item['agent']for item in items]))
 summary=[]
 for k in kset:
  z=[i for i in items if i['agent']==k]
  assert len(z)==24
  summary.append(dict(config=k,complete=sum(v['completed']for v in z),targets=sum(v['passed']for v in z),hits=sum(v['hits']for v in z),error=np.mean([v['meanMM']for v in z]),maxMM=max(v['maxMM']for v in z),steps=sum(v['stepCount']for v in z)))
 return sorted(summary,key=lambda x:(-x['targets'],-x['hits'],x['error']))
def equal_selection(workers):
 verify4();verify5()
 t=time.time();d=read('fit/tuning5.json')
 old=[v for v in d if not v['agent'].startswith('geoOnly')]
 a=ranking(old);assert a[0]['config']=='product_0.11'
 print('separate',a[:2],flush=True)
 joint=grid('joint');assert set(joint)==set(x['config']for x in a)
 new=evaluation5(TAG,MV,'Relay',joint,False,workers,n=12)
 b=ranking(new)
 assert len(old)==len(new)==672
 assert {(v['index'],v['leg'],v['goal'],v['prefix'])for v in old}=={(v['index'],v['leg'],v['goal'],v['prefix'])for v in new}
 print('joint',b[:2],flush=True)
 dump('results/equal_selection.json',dict(separate=a,joint=b,n=672,sequence='maximize complete 24-point hit trials, then total hits, then minimize mean error',elapsed=time.time()-t,utc=time.time()))
 np.savez_compressed('models/L5_JointTuned.npz',**joint[b[0]['config']])
if __name__=='__main__':equal_selection(int(sys.argv[1]))
