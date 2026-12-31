from core4 import *
@lru_cache(None)
def get3():return frozen()
def part(s,t):
 return next((u['tag']for u in s['events']if u['start']*4<=t<u['end']*4),'end')
def sample(j):
 assert j[1]in TRAIN+DEVS
 net=get3()
 a,g,i,l=j
 s,c,seed,h=case(*j)
 r=net.emit(s,c,seed,h)
 m=net.assess(r,s,a)
 au,pre=strict.certify(net.get()[0],r)
 x=r['raw'];n=len(x)
 slew=np.maximum(pre,np.maximum(x[:,2:4],x[:,10:12]))
 peak=int(np.argmax(slew.max(1)))
 v=m['expandedGap'];meas=m['measured'];segments=[]
 for z in s['events']:
  e=min(n,z['end']*4);b=z['start']*4
  if e<=b:break
  sl=slew[b:e];idx=int(np.argmax(sl.max(1)));q=b+idx
  segments.append([z['tag'],sl.max(),q,q-b,(e-q),int(sl.max(1).argmax()),int(sl[idx].argmax()),x[q,81],x[q,23:26],c[q//4],x[q,:4],x[q,8:12],pre[q],e-b])
 geom=v['sinceResetMm']
 zero=m['fromReset']
 if geom<0:
  gap,ids=ms.fullgap(np.vstack([r['q0'],x[:,80:131]]),net.get()[0]);idx=int(gap.argmin());gmin=[idx-1,int(ids[idx]//100),int(ids[idx]%100),gap[idx]*1000]
 else:gmin=None
 errs=[]
 if 'unloadAgreement'in m['mixedFailures']:
  for off in [5.,30.]:
   wh=np.argwhere((x[:,:2]<off)!=(x[:,8:10]<off))
   errs.append([[int(i),int(k),part(s,int(i)),float(x[i,k]),float(x[i,8+k])]for i,k in wh[:18]])
 act=m.get('pacing',{});leg=a=='Legacy'
 q=m['quality'].get('race',{})
 return dict(key=key(j),arm=a,job=j,slip=m['slipAll'],roll=m['rollPeakMM'],peak=peak,part=part(s,peak),early=n<len(c)*4,firstbad=m['firstOverSlip'],init=m['initialGap'],gmin=gmin,preGap=m['prefixGap'],passed=m['accepted'],old=m['strict'],mixed=m['mixed'],fail=m['mixedFailures'],clocks=errs,geom=geom,zero=zero,segments=segments,more=m.get('joint',act),stepErr=m['stepErrors'][:9],steps=n,sha=ahash(x),saf=m['safety']['full'],stop=m['stopped'],impact=q.get('peakBW'),knee=q.get('knee'),pen=q.get('penMM'),allGates=list(m.keys())if i==0 and l==1 else [])
def run(g,jobs):
 start=time.time();items=jobs4([g],NEWARMS+['Legacy'])
 out=[]
 with cf.ProcessPoolExecutor(jobs)as pool:
  for i,r in enumerate(pool.map(sample,items,buffersize=jobs*2)):
   out.append(r)
   if i%16==15:print(i+1,r['arm'],round(time.time()-start,2),sum(v['passed']for v in out[-16:]),flush=True)
   if i%32==31:dump('fit/base_'+g+'_'+r['arm']+'.json',out[-32:])
 print('done',sum(x['steps']for x in out))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
