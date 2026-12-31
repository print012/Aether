from integrate4 import *
from arcopt import *
def heelstat(A,arg):
 state,w,n,slot=arg
 y=A.run(state[0],n,w)
 if len(y)<50:return np.r_[agility(y),10,10,10,10,10]
 m=agility(y)
 ph=(y[:,1]*52).round()
 select=np.flatnonzero((ph==23)&(y[:,0]==slot))
 if not len(select):return np.r_[m,9,9,9,9,9]
 edge=y[select,143]+abs(y[select,144])
 corner=abs(y[select,144])
 sh=select-1;offset=1-y[sh,2].astype(int)
 vel=np.hypot(y[sh,98+offset],y[sh,90+offset])
 return np.r_[m,edge.max(),np.maximum(edge+.06,0).sum(),np.maximum(vel-.19,0).sum(),corner.mean(),vel.max()]
def hscore(v,n):
 h,e,vs,c,vmax=np.moveaxis(v[...,14:],-1,0)
 cost=losswide(v[...,:14],n)
 pos=lambda x:np.maximum(x,0.)
 return cost+7*pos(h+.12)+3.*e+21.*pos(vmax-.219)+8.*vs+3*c
def train(slot,epochs,workers,sd,tag,seed):
 rng=np.random.default_rng(seed);A=Lab(workers)
 band=slot-43;bank=48-slot
 w0=level4(edge=None)
 items=assemble(A,TRAIN,bank,w0)
 # Prefer paired cases with and without steering failures.
 print('cases',len(items),flush=True)
 def weight(x):return edgeparam(w0,x,band=band,trigger=0.,minimum=.0,angular=2.)
 def batch(xs,rows,n):
  candidates=[weight(x)for x in xs]
  z=np.stack(A.map(lambda t:heelstat(A,t),[(q,w,n,slot)for w in candidates for q in rows])).reshape(len(candidates),len(rows),-1)
  v=hscore(z,n);return v.mean(1)+.18*v.max(1)+.006*np.mean(xs**2,(1,2,3)),z
 x=np.zeros((8,10,6));v=x.copy();win=x.copy()
 nall=52*22
 s,z=batch(x[None],items,nall);original=z[0]
 raw=hscore(original,nall);focus=np.where(raw>10.)[0];sel=np.unique(np.r_[focus,np.argsort(raw)[::7]])
 T=[items[i] for i in sel]
 if len(T)<6:T=items
 print('base',round(s[0],2),len(T),briefS(original[:,:14]),flush=True)
 for it in range(epochs):
  if it in (0,int(epochs*.68)):
   n=52*(15 if not it else 22)
   s,v0=batch(win[None],T,n);best=s[0];record=v0[0];x=win.copy()
  amp=sd*.062**(it/epochs)
  d=rng.normal(size=(7,*x.shape))*amp
  d[:,:,1:9]=.52*d[:,:,1:9]+.28*(d[:,:,:8]+d[:,:,2:])
  d*=np.array([.86,.41,.53,.39,.39,.22,.26,.36])[None,:,None,None]
  d*=np.array([.61,.25,.56,.75,.78,1.1])[None,None,None,:]
  if it%3==1:d[1:6,:,:,:5]*=.09
  if it%3==0:d[2:5,:,7:,:]=0
  d[0]=v*.73
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  prior=np.sqrt(np.clip(hscore(record,n),5,40));ids=rng.choice(len(T),min(4,len(T)),False,p=prior/prior.sum())
  score,q=batch(pop,[T[i]for i in ids],n);o=score.argsort()
  new=.57*pop[o[0]]+.43*pop[o[:4]].mean(0);v=.58*v+new-x;x=new
  if it%3==2 or it==epochs-1:
   top=np.stack([x,pop[o[0]]]);f,r=batch(top,T,n)
   if f.min()<best:
    z=f.argmin();best=f[z];win=top[z].copy();record=r[z]
   else:x=win.copy();v*=.5
  if not it or it%12==11 or it==epochs-1:
   s,m=batch(win[None],items,nall)
   print(it,round(best,2),round(s[0],2),briefS(m[0,:,:14]),round(time.time()-A.t0,2),flush=True)
   off=EDGE+16+band*512
   dump(f'fit/{tag}.json',dict(original=original,after=m[0],energy=s[0],config=weight(win)[off:off+512],band=band,epoch=it,stats=A.stats()))
   np.save('tmp/'+tag+str(it)+'.npy',win)
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5],int(sys.argv[6]))
