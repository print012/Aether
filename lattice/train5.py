from experience5 import *
from match4 import verify4
TAG='L34'
METH=['Geometry','Damped','Wrong','Few','Split','Joint','Quiet']
CFG={'Geometry':None,'Damped':dict(mode='geometry',scale=.67)}
SPEC={'Split':('separate','aligned',16),'Few':('separate','aligned',2),'Wrong':('separate','scramble',16),'Joint':('joint','aligned',16),'Quiet':('slow','aligned',16)}
def store5(name):
 return 'models/experience_'+name
def file5(name):
 return 'models/L5_'+name+'.npz'
def learned(name):
 if name in CFG:return CFG[name]
 return from_disk(file5(name))
def reindex(name):
 source,control,num=SPEC[name];path=store5(source)
 summary=read(path+'.json')
 assert summary['hash']==sha(path+'.npz') and summary['weights']==L3HASH and summary['reflex']==netinfo(TAG)['sha']
 with np.load(path+'.npz')as z:
  X=z['X'];U=z['U'];counts=z['counts']
 lo=0
 for n,r in zip(counts,summary['rows']):
  assert ahash(np.column_stack([X[lo:lo+n],U[lo:lo+n]]))==r['samples']
  lo+=n
 n=int(sum(counts[:num]));rows=summary['rows'][:num]
 model,wall=memory_fit(X[:n],U[:n],form='product',mode='inverse',control=control,reg=.11)
 meta=dict(source=source,control=control,episodes=num,samples=n,steps=sum(x['steps']for x in rows),time=sum(x['wall']for x in rows),fitting=wall,complete=sum(x['complete']for x in rows),safe=sum(x['zero']for x in rows),elements=sum(v.size for v in model.values()if isinstance(v,np.ndarray)))
 return model,meta
def fit5(workers):
 verify4()
 assert not Path('recall.lock.json').exists()
 t=time.time();summary={}
 for label,kind,mode in [('separate','Relay','separate'),('joint','Relay','joint'),('slow','Quiet','separate')]:
  file=store5(label)
  if not Path(file+'.json').exists():
   X,U,data=collect5(TAG,kind,mode,MEM,16,workers,32,file)
  else:data=read(file+'.json')
  if label=='separate':
   with np.load(file+'.npz')as fresh,np.load('tmp/xb_Crane.npz')as old:
    assert np.array_equal(fresh['X'],old['X']) and np.array_equal(fresh['U'],old['U'])
   print('separate observations and actions identical to previous pilot generator',flush=True)
  summary[label]=dict(steps=data['steps'],seconds=data['seconds'],wall=data['elapsed'],n=data['states'],episodes=data['episodes'])
 cost={}
 for name in METH:
  if name in CFG:
   cost[name]=dict(source=None,control=name,episodes=0,samples=0,steps=0,time=0.,fitting=0.,complete=0,safe=0,elements=0);continue
  model,bill=reindex(name);np.savez_compressed(file5(name),**model)
  for k,v in learned(name).items():assert np.array_equal(v,model[k])
  bill['sha']=sha(file5(name));bill['bytes']=Path(file5(name)).stat().st_size;cost[name]=bill
  print('fit',name,bill['samples'],bill['steps'],bill['safe'],bill['elements'],flush=True)
 dump('results/budget5.json',dict(fitted=cost,data=summary,aggregate=sum(q['steps']for q in summary.values()),wall=time.time()-t,utc=time.time(),l3=L3HASH,l4=netinfo(TAG)['sha']))
if __name__=='__main__':fit5(int(sys.argv[1]))
