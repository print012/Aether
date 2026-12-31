from frictionfit import *
from combos import *
def scored(A,p,w,n=350):
 y=A.run(p,n,w)
 if len(y)<n:return [9.,9.,100.,0.,0.,0.,9.,10.,10.,2.]
 sl=slip(y);cl,h,agr,sh,trip,r=moments(y)
 return [sl.max(),np.maximum(sl-.21,0).sum(),r,cl,h,y[:,18].min()*1000,bw(y).max(),y[:,120].max(),np.mean((y[:,5]-y[:,50])**2)**.5,1-agr+trip+sh]
def training(group,epochs,threads):
 pool=Lab(threads);rng=np.random.default_rng(4918+group)
 old=read('fit/grip%d.json'%group)
 inputs=read('fit/slipbank%d.json'%group)['cases']
 items=[q for q in inputs if q['job'][0]in ('Walk','Main')and ((q['v0']>.713 and q['v0']<.746)if group==0 else q['v0']>.808 and q['v0']<.913)]
 items.sort(key=lambda a:-a['peak'])
 # Use the start of the actual cycle, before changes in sensed pressure.
 base=rootpush(.65)
 bounds=[.712,.747] if group==0 else [.811,.88]
 def snap(ctx):
  j=ctx['job'];nq=j[:4]
  if not group:b=pool.point(nq,samples_ach(j))
  else:b=get(pool,nq,'down')
  t=ctx['t']-100
  if b.pos>t:t=b.pos
  a=pool.jump(b,t,base)
  y=pool.run(a,178,base)
  p=next((i for i in range(len(y)) if y[i,1]==0 and bounds[0]<y[i,3]<bounds[1] and ((y[i,68]<-.035)if group else (y[i,68]>.035))),None)
  if p is None:return None
  return pool.jump(a,a.pos+p,base)
 B=[q for q in pool.map(snap,items)if q]
 print('B',len(B),len(items),flush=True)
 def code(t):
  w=define(base,group,t[4:]*.002,np.clip(t[0],.104,.195),np.clip(t[1],.21,.76),80.,np.clip(t[2],6.,52.))
  k=13516+group*64;w[k+6]=max(0.,t[3]);w[k+10:k+12]=bounds
  return w
 def val(xs,b):
  ws=list(map(code,xs))
  z=np.array(pool.map(lambda t:scored(pool,*t),[(q,w)for w in ws for q in b])).reshape(len(ws),len(b),-1)
  s,e,r,c,h,g,p,u,v,t=np.moveaxis(z,-1,0)
  pos=lambda x:np.maximum(x,0.)
  l=145*pos(s-.211)+245*pos(s-.241)+60*e+.64*pos(r-43)+2*pos(r-48)+3*pos(30.5-c)+2*pos(30.5-h)+.46*pos(5-g)+.3*p+145*pos(u-.010)+40*u+2*v+12*t
  return l.mean(1)+.35*l.max(1)+.008*np.mean(xs[:,4:]**2,axis=1),z
 def desc(z):
  s,e,r,c,h,g,p,u,v,t=z.T
  return clean([sum(s>=.25),s.max(),s.mean(),r.max(),c.min(),h.min(),p.max(),u.max(),sum(t)])
 choices=np.zeros((3,46));choices[:,0]=[.137,.142,.156];choices[:,1]=[.352,.423,.54];choices[:,2]=[23,31,40]
 choices[1,4:]=np.ravel(old['x'][3:])*1.35
 choices[2,4:18]=np.array([-2.,0.,0.,1.9,-.70,0.,0.,0.,-1.4,0.,0.,0.,.9,0.])
 f,vals=val(choices,B)
 for q in vals:print('initial',desc(q))
 z0=vals[0];id=f.argmin();s=z0[:,0]
 order=np.argsort(s)
 focus=np.unique(np.r_[order[-5:],order[np.linspace(0,len(B)-1,9).astype(int)]])
 S=[B[i] for i in focus]
 x=choices[id].copy();win=x.copy();v=x*0;best=f[id];record=vals[id]
 std=np.r_[.016,.06,4.5,.053,np.full(42,.72)]
 for j in range(epochs):
  d=rng.normal(size=(8,len(x)))*std*.045**(j/epochs);d[0]=.7*v
  pop=np.vstack([x,x+d,x-d,win])
  batch=np.unique(np.r_[order[-3:],np.argsort(record[:,0]+.05*record[:,9])[-4:],rng.choice(focus,min(3,len(focus)),False)])
  score,buf=val(pop,[B[k]for k in batch]);ids=score.argsort()
  new=.6*pop[ids[0]]+.4*pop[ids[:4]].mean(0)
  v=.6*v+new-x;x=new
  if not j or j%4==3 or j==epochs-1:
   picks=np.stack([x,pop[ids[0]]])
   s1,res=val(picks,B)
   if min(s1)<best:
    k=int(s1.argmin());best=s1[k];win=picks[k].copy();record=res[k]
   else:x=win.copy();v*=.5
   if j%12==11 or not j or j==epochs-1:
    print(j,round(float(best),4),desc(record),round(time.time()-pool.t0,2),flush=True)
    k=13516+group*64;dump(f'fit/newgrip{group}.json',dict(weights=code(win)[k:k+64],score=best,epoch=j,cost=pool.stats(),before=z0,after=record))
if __name__=='__main__':training(*map(int,sys.argv[1:]))
