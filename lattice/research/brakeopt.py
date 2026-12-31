from brakefit import *
def makebrake(x):
 w=brake(.44,.26);v=x
 for stage,baseoff in enumerate([132,532]):
  w[baseoff:baseoff+6]+=v[stage*6:stage*6+6]*np.array([.072,.072,.05,.05,.036,.036])
 for l in range(2):
  t=12+105*l;s=532+8+182*l
  w[s:s+63]=.0017*v[t:t+63]*(.49 if l==0 else 1.)
  w[s+77:s+119]=v[t+63:t+105]*(.00035 if l==0 else .00054)
 return w
def brakecost(q):
 r,s,p,c,h,g,d,b,v,m=np.moveaxis(q,-1,0);pos=lambda x:np.maximum(0,x)
 return .7*pos(r-43)+pos(r-48)+100*pos(s-.218)+205*pos(s-.246)+1.8*pos(p-1.95)+1.25*pos(d-10.5)+4*pos(31-h)+3*pos(31-c)+3*pos(5-g)+b*15+45*pos(v-.15)+6.*pos(m-.017)
def fit(epochs=100,pool=10,seed=844,name='brake'):
 rng=np.random.default_rng(seed);A=Lab(pool)
 def obtain(group):
  jobs=[(a,g,i,l)for g in group for a in ['Legacy','Walk']for i in range(16)if a=='Legacy' or i%3==0 for l in (1,-1)]
  def point(j):
   st=get(A,j,'stop')
   return A.jump(st,at(st.s,'stop')-140)
  return A.map(point,jobs)
 def trial(x):
  b,w=x
  y=A.run(b,540,w)
  if len(y)<540:return [100.,5.,10.,0.,0.,-20.,30.,1.,8.,8.]
  sl=np.maximum(y[:,10:12],y[:,12:14]);load=hi(y);t=140
  # Longest loaded distance for each limb since the latest actual lift.
  roll=[0.];h=[];c=[];fault=0
  for k in (0,1):
   off=[(i,j)for i,j in chunks(load[:,k]<5)if j-i>=4]
   for ind,(i,j)in enumerate(off):
    if j<51:continue
    end=off[ind+1][0]if ind+1<len(off)else len(y)
    roll.append(sl[j:end,k].sum()*5)
    if i>100:
     h.append((y[i:j,16+k].max()-y[max(0,i-15),16+k])*1e3);c.append(y[i:j,14+k].max()*1e3)
   if len([i for i,j in off if i>=140])>2:fault+=1
  return [max(roll),sl[140:].max(),bw(y)[140:].max(),min(c,default=0.),min(h,default=0.),y[140:,18].min()*1000,y[140:,19].max()*1e3,fault,abs(y[-12:,5:8]).max(),y[:,120].max()]
 B=obtain([F,F2]);hold=obtain([V])
 def batch(xs,B,p=None):
  weights=list(map(makebrake,xs))if p is None else p
  vals=np.stack(A.map(trial,[(a,w)for w in weights for a in B])).reshape(len(weights),len(B),10)
  loss=brakecost(vals)
  return loss.mean(1)+.24*loss.max(1)+.020*np.mean(xs*xs,1),vals
 def desc(z):
  r,s,p,c,h,g,d,b,v,m=z.T
  return list(np.round([np.sum(r>=50),r.max(),r.mean(),sum(s>=.25),s.max(),p.max(),h.min(),g.min(),d.max(),b.sum()],5))
 x=np.zeros(222);v=x.copy();best,res=batch(x[None],B);best=best[0];record=res[0];win=x.copy()
 base=batch(x[None],hold,[zeros()])[1][0]
 print('init',desc(record),desc(base),flush=True)
 for j in range(epochs):
  sig=.6*(.065**(j/(epochs-1)))
  d=rng.normal(size=(8,len(x)))*sig
  d[0]=v*.72
  pop=np.vstack([x,x+d,x-d,win]);idx=brakecost(record).argsort()
  sub=np.unique(np.r_[idx[-6:],rng.choice(len(B),9,replace=False)])
  score,buf=batch(pop,[B[k] for k in sub])
  ids=score.argsort()
  nex=.58*pop[ids[0]]+.42*pop[ids[:5]].mean(0)
  v=.52*v+nex-x;x=nex
  if j%4==3 or j==0 or j==epochs-1:
   finalists=np.array([x,pop[ids[0]]]);sc,vals=batch(finalists,B)
   k=int(sc.argmin())
   if sc[k]<best:
    best=sc[k];win=finalists[k].copy();record=vals[k]
   else:x=win.copy();v*=.42
   if j%12==11 or not j or j==epochs-1:
    dev=batch(win[None],hold)[1][0]
    print(j,round(best,3),round(time.time()-A.t0,2),desc(record),desc(dev),flush=True)
    dump('fit/'+name+'.json',dict(weight=makebrake(win)[128:940],parameters=win,cost=A.stats(),before=base,dev=dev,fit=record,epoch=j))
 print(A.stats(),flush=True)
if __name__=='__main__':fit(int(sys.argv[1]),int(sys.argv[2]))
