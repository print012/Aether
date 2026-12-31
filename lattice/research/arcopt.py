from candidate import *
def unwrap4(a):
 cfg=np.array(a);return cfg[16:996].reshape(70,14)*1e3
def losswide(val,count):
 s,fail,sl,cl,g,p,e,over,pen,dip,brush,clear,d,n=np.moveaxis(val,-1,0)
 pos=lambda x:np.maximum(0.,x)
 tile=(n<count)
 hard=65*tile + 80*pos(1.-n/count)+7*pos(-g)+5*(g<0)+2.2*pos(1.5-g)
 cost=7.2*np.log1p(24*pos(s-.222))+2.2*np.log1p(3*e)+3.6*pos(s-.25)+minv(3.,sl)*2.4+fail*2.2+2.1*sl**.61
 toe=(3.2*pos(.12-dip)+2.2*brush)+3.8*clear+2.*pos(30.6-cl)
 cond=1.12*pos(p-2.7)+.45*pos(pen-11)+.5*pos(p-2.55)
 return hard+cost+toe+cond+33*d
def minv(x,y):return np.minimum(x,y)
def briefS(q):
 s,fail,sl,cl,g,p,e,over,pen,dip,brush,clear,d,n=q.T
 return clean([len(q),sum((s<.25)&(cl>=30)&(g>=0)&(n>=936)),sum(fail>0),sum(sl>0),sum(g<0),sum(n<936),s.max(),s.mean(),cl.min(),g.min(),dip.min(),d.max()])
def augment(rng,dim,num,bank):
 n=10
 if num%4==0:
  d=sampling(rng,n,1)
 elif num%4==1:
  d=sampling(rng,n,1);d[:,:65]=np.repeat(rng.normal(size=(n,5,14)),13,axis=1)*.6;d[:,65:]*=1.85
 else:
  d=sampling(rng,n,1)
  d[:,65:]*=.75
  theta=np.linspace(0.,1.,13)
  if num%4==2:
   d[:,:65]*=np.tile(.08+np.exp(-((theta-.32)/.195)**2),5)[None,:,None]
  else:
   d[:,:65]*=np.tile(.08+np.exp(-((theta-.77)/.225)**2),5)[None,:,None]
 d[1:4,:,0::7]*=.1;d[1:4,:,3::7]*=.1
 d[4:7,:,1::7]*=.1;d[4:7,:,2::7]*=.1;d[4:7,:,5::7]*=.1
 if num%3==0:d[2:6,:,:7]=0.
 if num%3==1:d[2:6,:,7:]=0.
 return d
def train_arc(bank,tag,loops,pool,scale,seed,start='default'):
 A=Lab(pool);rng=np.random.default_rng(seed)
 base=v2(sm=False)
 if start=='default':
  initial=read('fit/turn%d.json'%(48-bank))['config'];x=unwrap4(initial) if bank<2 else np.zeros((70,14))
 elif start=='nil':x=np.zeros((70,14))
 else:x=unwrap4(read('fit/'+start+'.json')['config'])
 def code(x):return ws4(x,bank,base)
 z0=code(x);B=assemble(A,[F,F2,F3,F4],bank,base)
 print('pool',len(B),time.time()-A.t0,flush=True)
 def simulation(job):
  state,w,n=job
  y=A.run(state[0],n,w)
  return agility(y)
 def batch(xs,states,n):
  ws=list(map(code,xs))
  q=np.array(A.map(simulation,[(s,w,n)for w in ws for s in states])).reshape(len(xs),len(states),-1)
  cost=losswide(q,n)
  return cost.mean(1)+.17*cost.max(1)+.006*np.mean(xs*xs,(1,2)),q
 n=52*21
 init=np.stack([np.zeros_like(x),x,x*.75,x*1.16])
 val,orig=batch(init,B,n)
 for i,q in enumerate(orig):print('start',i,round(val[i],3),briefS(q),flush=True)
 x=init[val.argmin()].copy()
 risk=losswide(orig[0],n)
 target=np.flatnonzero((risk>8.)|(losswide(orig[val.argmin()],n)>5.))
 easy=np.setdiff1d(np.arange(len(B)),target)
 mid=np.unique(np.r_[target, easy[::max(1,len(easy)//5)]])
 T=[B[i]for i in mid];count=len(T)
 v=x*0;win=x.copy();best=1e9
 for j in range(loops):
  if j in [0,int(.6*loops)]:
   n=52*(15 if j==0 else 22)
   score,vals=batch(win[None],T,n);best=score[0];record=vals[0];x=win.copy()
  d=augment(rng,10,j,bank)*scale*.095**(j/loops)
  d[0]=v*.83
  if j%5==2:d[7]=win*rng.normal()*.087
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  bad=losswide(record,n)
  prob=np.minimum(50.,bad+4.)**.78;prob/=prob.sum()
  keys=rng.choice(count,min(4,count),replace=False,p=prob)
  batchscore,raw=batch(pop,[T[i]for i in keys],n)
  order=batchscore.argsort()
  new=.51*pop[order[0]]+.49*pop[order[:5]].mean(0)
  v=.53*v+new-x;x=new
  if j%3==2 or j==loops-1:
   finalists=np.stack([x,pop[order[0]]])
   scores,z=batch(finalists,T,n)
   k=scores.argmin()
   if scores[k]<best:
    win=finalists[k].copy();best=scores[k];record=z[k]
   else:
    x=win.copy();v*=.38
  if j%12==11 or j==loops-1 or j==0:
   sv,q=batch(win[None],B,52*22);q=q[0]
   print(j,round(best,2),round(sv[0],2),briefS(q),round(time.time()-A.t0,2),flush=True)
   p=2048+bank*1024
   dump(f'fit/{tag}.json',dict(stats=A.stats(),baseline=orig[0],after=q,config=code(win)[p:p+1024],bank=bank,score=sv[0],epoch=j))
   np.save('tmp/'+tag+str(j)+'.npy',win)
if __name__=='__main__':train_arc(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]),sys.argv[7])
