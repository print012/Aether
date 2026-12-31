"""Post-hoc module attribution on already published conditions, never part of selection or the main denominator."""
from match4 import *
from analysis4 import savecsv,average,val
SUBSETS={
 'Unloading':(['Main','Dash','Surge'],[1024]),
 'Brake':(['Clear'],[128]),
 'PushOff':(['Tempo'],[1400]),
 'Heel':(['Tempo'],[1152]),
 'Friction':(['Walk'],[13500]),
 'Buffer':(['Main'],[14500]),
 'Curve':(['Hard','Lane'],[0,3072,4096,22152,22664])
}
def removal(j):
 name,a,g,i,l=j
 motor=policy('L34');w=motor.l4;mask=SUBSETS[name][1]
 u=w.copy();assert np.all(w[mask]!=0);u[mask]=0.
 motor.l4=u
 try:z=record((a,g,i,l,'L34'))[0]
 finally:motor.l4=w
 return dict(component=name,task=a,group=g,index=i,side='L'if l>0 else 'R',disabled=mask,arraySHA=ahash(u),state=z['state'],request=z['request'],steps=z['steps'],raw=z['raw'],control=z['control'],passed=z['passed'],complete=z['completed'],mixed=z['mixed'],strictZero=z['strictZero'],peak=z['slip'],rollMM=z['rollMM'],knee=z['knee'],impact=z['impact'],why=z['why'],dLoad=z['dLoad'],dSlip=z['dSlip'])
def test(workers,report=True):
 verify4();start=time.time()
 original=archive4()
 cases=[(k,a,g,i,l)for k,(arms,idx)in SUBSETS.items()for a in arms for g in (['Final']if a=='Clear'else [B,B2]) for i in range(16)for l in (1,-1)]
 output=[]
 with cf.ProcessPoolExecutor(workers)as pool:
  for j,x in enumerate(pool.map(removal,cases,buffersize=workers*3)):
   k,a,g,i,l=cases[j];ref=original[identifier(['motor',a,g,i,l,'L34'])]['metrics']
   assert x['request']==ref['request']and x['state']==ref['state'] and max(x['dLoad'],x['dSlip'])<1e-8
   x.update(fullPassed=ref['passed'],fullMixed=ref['mixed'],fullImpact=ref['impact'],fullKnee=ref['knee'],fullSlip=ref['slip'],fullRoll=ref['rollMM'],identical=ref['control']==x['control'])
   output.append(x)
   if j%48==47:print(j+1,len(cases),round(time.time()-start,1),flush=True)
 summary=[]
 for comp,(arms,mask)in SUBSETS.items():
  for task in arms:
   q=[x for x in output if x['component']==comp and x['task']==task]
   useIm=[z for z in q if z['impact']is not None and z['fullImpact']is not None]
   row=dict(component=comp,arm=task,n=len(q),removed=val(q,'passed'),full=val(q,'fullPassed'),removedMixed=val(q,'mixed'),fullMixed=val(q,'fullMixed'),sameControl=val(q,'identical'),gain=sum(x['fullPassed']and not x['passed']for x in q),lost=sum(x['passed']and not x['fullPassed']for x in q),impactN=len(useIm),removedImpact=average(useIm,'impact'),fullImpact=average(useIm,'fullImpact'),removedRoll=average(q,'rollMM'),fullRoll=average(q,'fullRoll'))
   summary.append(row)
   print(comp,task,len(q),row['removed'],row['full'],row['removedMixed'],row['fullMixed'],row['sameControl'],flush=True)
 digest=hashlib.sha256(json.dumps(output,separators=(',',':'),default=lambda x:x.tolist()).encode()).hexdigest()
 data=dict(n=len(output),steps=sum(x['steps']for x in output),digest=digest,seconds=time.time()-start,workers=workers,code=sha(__file__),models=SUBSETS,summary=summary)
 if report:
  savecsv('ablation.csv',output);dump('results/ablation.json',data)
 else:
  old=read('results/ablation.json')
  assert old['digest']==digest and old['code']==sha(__file__)
  if 'log'in sys.argv:dump('results/ablation_replay.json',dict(n=data['n'],steps=data['steps'],digest=digest,seconds=data['seconds']))
 print('all checked',len(output),digest,flush=True)
if __name__=='__main__':test(int(sys.argv[1]),'repeat'not in sys.argv)
