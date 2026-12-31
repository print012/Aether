"""Critical contact curriculum, unroll from before steering, propagate errors to later exchanges only once first contacts hold."""
from selection4 import *
from arcopt import *
def gather(A,group,base,slot):
 arms=['Hard','Lane'];picks=[14,15] if slot==48 else [11,12,13,14]
 jobs=[(a,g,i,l)for g in group for a in arms for i in picks for l in (1,-1)]
 def trial(j):
  q=get(A,j,'run')
  a=at(q.s,'race');b=end(q.s,'race')
  start=next((i*4 for i in range(a//4,b//4) if abs(q.c[i,1])>.0001),None)
  if start is None:return
  s=A.jump(q,start-8,base)
  y=A.run(s,350,base)
  if np.sum(y[:,0]==slot)<72:return
  return s
 return [s for s in A.map(trial,jobs) if s]
def feature_loss(y,n,slot):
 L=len(y)
 if L<81:return [250.,30.,30.,-15.,0.,15.,L,6.,0.,0.]
 ix=np.flatnonzero((y[:,0]==slot)&(abs(y[:,1]-23./52)<1.e-6))
 if not len(ix):return [250.,30.,30.,-15.,0.,15.,L,6.,0.,0.]
 ix=ix[(ix>=23)&(ix+28<L)]
 if not len(ix):return [250.,30.,30.,-15.,0.,15.,L,6.,0.,0.]
 j=ix[:,None]+np.arange(-23,29)
 z=y[j];s=z[:,0,2].astype(int)
 sel=np.arange(len(s))
 h=z[sel,:,14+s]*1000
 cl=h.max(1);dip=h[:,18:28].min(1)
 g=z[:,:,18].min(1)*1000
 edge=y[ix,143]+np.abs(y[ix,144])
 vel=np.hypot(y[ix-1,98+(1-s)],y[ix-1,90+(1-s)])
 peak=z[:,:,10:14].max((1,2))
 load=np.maximum(z[:,:,8:10].sum(2),z[:,:,40:42].sum(2)).max(1)/441.405855
 observed=peak>.65
 # Including all catastrophic contacts in the objective can reward an early fall. Cap propagation after a trip.
 causal=np.r_[1.,np.cumprod(np.where(observed,.25,np.where(g<0,.72,.983)))[:-1]]
 pos=lambda x:np.maximum(0.,x)
 slip=12*np.log1p(pos(peak-.223)*22.)+2.5*(peak>=.25)+28*pos(np.minimum(.6,peak)-.235)
 risk=2.1*pos(30.55-cl)+7.*pos(.19-dip)+1.4*pos(3-g)+4*pos(.25-g)+5.5*pos(edge+.17)+15*pos(vel-.206)+.6*pos(load-2.7)
 bad=(peak>.35)|(g<0)|(cl<29.98)
 fail=np.flatnonzero(bad)
 first=int(fail[0] if len(fail)else len(ix))
 scalar=np.sum((slip+risk)*causal)/max(len(ix),1)
 scalar+=95*(len(ix)-first)/max(1,len(ix))+18*np.mean(bad)+5*(peak.max()>=.25)+115*max(0,1-L/n)
 return [scalar,peak.max(),np.sum(bad),g.min(),cl.min(),load.max(),L,dip.min(),first,len(ix)]
def full(A,w,items,n,slot):
 def q(a):
  return feature_loss(A.run(a,n,w),n,slot)
 return np.stack(A.map(q,items))
def train(tag,slot,loops,pool,scale,seed):
 rng=np.random.default_rng(seed);A=Lab(pool)
 bank=48-slot
 base=select4();k=2048+bank*1024;base[k:k+1024]=0.
 if slot==48:base[14]=.0026
 items=gather(A,TRAIN,base,slot)
 print('n',len(items),[q.job for q in items[:8]],flush=True)
 def wts(x):return ws4(x,bank,base,knobs=[1.,.036,0.,0.,0.,.75])
 def sim(t):
  q,w,n=t;return feature_loss(A.run(q,n,w),n,slot)
 def batch(xs,b,n):
  ws=list(map(wts,xs))
  z=np.stack(A.map(sim,[(q,w,n)for w in ws for q in b])).reshape(len(ws),len(b),10)
  loss=z[:,:,0]
  return loss.mean(1)+.16*loss.max(1)+.009*(xs*xs).mean((1,2)),z
 def status(q):
  e,p,o,g,c,l,k,d,t,m=q.T
  return clean([len(k),sum((p<.25)&(c>=30)&(g>=0)&(k>=1100)),int(sum(k>=1100)),p.mean(),e.mean(),t.mean(),t.min(),c.min(),g.min(),d.min()])
 orig=full(A,base,items,1170,slot)
 print('base',status(orig),flush=True)
 x=np.zeros((70,14));v=x.copy();win=x.copy()
 for j in range(loops):
  if j in [0,int(.21*loops),int(.42*loops),int(.68*loops),int(.88*loops)]:
   n=next(a for t,a in [(0.20,326),(.42,450),(.68,720),(.88,928),(1.1,1170)]if round(t*loops)>j)
   best,R=batch(win[None],items,n);best=best[0];R=R[0];x=win.copy();v*=.2
  d=augment(rng,10,j,bank)*scale*.057**(j/loops)
  if j%7<2:
   d[1:5,:,1::7]*=2.5;d[1:5,:,5::7]*=2.75;d[1:5,:,2::7]*=2.
  if j%3==0:d[1:4,:13]*=2.65
  if j%3==1:d[1:4,13:26]*=2.65
  d[0]=v*.77
  pop=np.concatenate([x[None],x+d,x-d,win[None]])
  idx=rng.choice(len(items),5,False)
  s,r=batch(pop,[items[i]for i in idx],n);o=np.argsort(s)
  new=.67*pop[o[0]]+.33*pop[o[:5]].mean(0);v=.54*v+new-x;x=new
  if j%3==2 or j==loops-1:
   picks=np.stack([x,pop[o[0]]])
   sc,_,=batch(picks,items,n)
   if sc.min()<best:best=sc.min();win=picks[sc.argmin()].copy()
   else:x=win.copy();v*=.43
  if j%15==14 or j==0 or j==loops-1:
   q=full(A,wts(win),items,1170,slot)
   print(j,n,round(best,2),status(q),round(time.time()-A.t0,2),flush=True)
   dump('fit/'+tag+'.json',dict(slot=slot,config=wts(win)[k:k+1024],epoch=j,stats=A.stats(),before=orig,after=q))
   np.save('tmp/'+tag+str(j)+'.npy',win)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]))
