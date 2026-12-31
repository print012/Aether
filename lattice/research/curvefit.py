from rscreen import *
from development import mix0
def clean(a):return np.round(a,4).tolist()
def pulses(v):
 edges=np.r_[0,np.flatnonzero(v[1:,1]<v[:-1,1]-.26)+1,len(v)]
 return zip(edges[:-1],edges[1:])
def agility(y,t=0):
 n=len(y)
 if n<40:return np.array([4,1,0,0,-5,8,8,10,16,-3,4,12,0,0])
 sl=slip(y);gap=y[:,18].min()*1e3;force=bw(y)
 sw=1-2*y[:,2];cl=[];dip=[];load=[];elev=[]
 # score the physical critical 5ms samples near the mid-swing brush, not the natural toe-off contact.
 for i,j in pulses(y):
  if j-i<42:continue
  k=int(y[i,2]);cl.append(y[i:j,14+k].max()*1e3)
  dip.append(y[i+19:i+27,14+k].min()*1e3)
  load.append(force[i:j].max())
  elev.append((y[i:j,16+k].max()-y[i,16+k])*1000.)
 if not cl:cl=[0];dip=[0];elev=[0]
 p=np.maximum(sl-.228,0.)
 return np.array([sl.max(),np.sum(sl>.65),np.sum(sl>.25),min(cl),gap,force.max(),p.sum(),np.maximum(sl-.235,0.).max(),y[:,19].max()*1000,min(dip),np.maximum(.18-np.array(dip),0.).sum(),(30.45-np.array(cl)).clip(min=0).sum(),y[:,120].max(),n])
def loss(z,refn):
 s,fault,sl,c,g,p,e,over,pen,dip,brush,clear,d,nn=np.moveaxis(z,-1,0)
 pos=lambda x:np.maximum(0.,x)
 penalty=58*(nn<refn)+pos(1.-nn/refn)*100.
 edge=2.8*pos(.15-dip)+2.*brush+1.4*pos(.4-dip)
 load=.55*pos(p-2.62)+.45*pos(pen-10.85)
 slip=4.5*np.log1p(pos(s-.222)*25.)+2.5*pos(s-.241)+2.8*np.log1p(e*2)+.95*sl+1.15*fault+1.9*(s>=.25)
 geom=1.*pos(3-g)+2.0*pos(.5-g)+2.1*clear+2.2*pos(30.4-c)
 return penalty+edge+load+slip+geom+10.*d
def ws4(z,bank=1,default=None,std=.001,knobs=None):
 w=mix0()if default is None else default.copy()
 cfg=[1.,.052,0.,0.,0.,.73]if knobs is None else knobs
 kk=2048+bank*1024;w[kk:kk+6]=cfg
 w[kk+16:kk+996]=z.ravel()*std
 return w
def assemble(A,group,bank,wp,arms=['Hard','Lane'],detailed=False):
 picks={0:[14,15],1:[11,12,13,14],2:[7,8,9,10,11],8:[0,1,2],9:[1,2,3,4],10:[4,5,6,7]}
 inp=[(a,g,i,l)for a in arms for g in group for i in picks[bank]for l in (1,-1)]
 def trial(j):
  a=get(A,j,'run');e=event(a.s,'race')
  t0=at(a.s,'race');t1=end(a.s,'race')
  k=np.flatnonzero(abs(a.c[:,1])>.0001)[0]*4
  if k<t0:k=int(np.flatnonzero(abs(a.c[t0//4:t1//4,1])>.0001)[0])*4+t0
  q=A.jump(a,max(a.pos,k-120),wp)
  y=A.run(q,t1-q.pos+64,wp)
  idx=np.where((y[:,0]=={0:48,1:47,2:46,8:43,9:44,10:45}[bank])&(y[:,1]==0)&(np.arange(len(y))+q.pos>=k-58))[0]
  if len(idx)<2:return
  i=idx[0]
  if len(idx)>2 and idx[1]+q.pos<=k:i=idx[1]
  start=A.jump(q,q.pos+i,wp)
  return (start,agility(y[i:i+13*52]),agility(y[i:i+24*52]),int(k-start.pos))
 return [v for v in A.map(trial,inp)if v is not None]
def sampling(rng,n,mode=0):
 # Correlated triangular units across neighboring step phases.
 a=rng.standard_normal((n,5,13,14))
 a[:,0]*=.54;a[:,1]*=.64;a[:,2]*=.41;a[:,4]*=.2
 if mode==0:a[:,4]=0
 a[:,:,1:-1,:]=.55*a[:,:,1:-1,:]+.275*(a[:,:,:-2,:]+a[:,:,2:,:])
 a[:,:,:,6::7]*=.06
 scale=np.tile([1,.68,.65,.92,.94,.62,.73],2)
 b=rng.standard_normal((n,5,14))*.075
 x=np.concatenate([a.reshape(n,65,14),b],axis=1)
 x*=scale
 return x
def fit(bank,pool,epochs,step,name,seed=177,prior=None,mode=0):
 A=Lab(pool);rng=np.random.default_rng(seed+bank)
 base=mix0()
 if prior:base=prior.copy()
 sig=step*.001
 def gen4(v):return ws4(v,bank,base)
 B=assemble(A,[F,F2,F3],bank,base)
 print('cases',len(B),flush=True)
 def sim(t):
  b,w,n=t
  y=A.run(b[0],n,w)
  return agility(y)
 def batch(xs,cases,n):
  cand=list(map(gen4,xs))
  z=np.array(A.map(sim,[(b,w,n)for w in cand for b in cases])).reshape(len(xs),len(cases),-1)
  vals=loss(z,n)
  return vals.mean(1)+.30*vals.max(1)+.012*(xs**2).mean((1,2)),z
 x=np.zeros((70,14))
 def status(c):
  s,fault,sl,cl,g,p,e,o,pen,dip,brush,clear,d,nn=c.T
  return clean([len(c),sum((s<.25)&(cl>=30)&(g>=0)),sum(fault>0),sum(g<0),sum(cl<30),sum(nn<1000),s.max(),s.mean(),cl.min(),g.min(),p.max(),dip.min(),d.max()])
 y0=np.stack([v[2] for v in B]);print('init',status(y0),clean([r[3]for r in B]),flush=True)
 nall=52*22
 # Split signs, steering profiles and temporal offsets in every fit.
 scoring=loss(y0,nall)
 focus=np.where(scoring>4.)[0];print('focused',focus.tolist(),flush=True)
 if len(focus)<6:focus=scoring.argsort()[-6:]
 tr=focus[np.linspace(0,len(focus)-1,min(9,len(focus))).astype(int)]
 tr=np.unique(np.r_[tr,scoring.argsort()[:2]])
 full=[B[i]for i in tr]
 v=x.copy()
 best=1e9;win=x.copy()
 for j in range(epochs):
  if j==0 or j==int(epochs*.30) or j==int(epochs*.65):
   long=j>=int(epochs*.3)
   n=int(52*(8 if not long else 14 if j<int(epochs*.65)else 22))
   best,rec=batch(x[None],full,n);best=best[0];rec=rec[0]
   win=x.copy()
  rate=step*.072**(j/max(epochs-1,1))
  batchid=np.unique(np.r_[np.argsort(loss(rec,n))[-2:],rng.choice(len(full),min(4,len(full)),replace=False)])
  C=[full[i] for i in batchid]
  d=sampling(rng,8,mode)*rate;d[0]=v*.74
  # Alternate contact-only, lateral-only and full updates
  if j%4==2:d[2:5,:,[1,2,5,8,9,12]]=0.
  if j%4==1:d[2:6,:,[0,3,4,7,10,11]]=0.
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  f,trial=batch(pop,C,n)
  order=f.argsort()
  nextx=.65*pop[order[0]]+.35*np.mean(pop[order[:4]],0)
  v=.58*v+nextx-x;x=nextx
  if j%3==2 or j==epochs-1:
   finalists=np.stack([x,pop[order[0]]])
   scores,vals=batch(finalists,full,n)
   if scores.min()<best:
    k=scores.argmin();win=finalists[k].copy();best=scores[k];rec=vals[k]
   else:x=win.copy();v*=.43
  if not j or j%9==8 or j==epochs-1:
   f,allout=batch(win[None],B,nall)
   print(name,j,n,round(best,2),round(f[0],2),status(allout[0]),round(time.time()-A.t0,2),flush=True)
   dump('fit/'+name+'.json',dict(name=name,stats=A.stats(),epoch=j,n=n,bank=bank,baseline=y0,full=allout[0],params=win,config=gen4(win)[2048+bank*1024:2048+bank*1024+1024],loss=f[0]))
   np.save('tmp/'+name+'_'+str(j)+'.npy',win)
 print(A.stats(),flush=True)
if __name__=='__main__':fit(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5])
