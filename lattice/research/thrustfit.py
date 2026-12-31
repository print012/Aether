from safety4 import *
TURBO=25000
def lit(x,base):
 w=base.copy();w[TURBO:TURBO+6]=[1.,.006,.010,2.059,.15,.66]
 w[TURBO+8:TURBO+218]=np.ravel(x)*.001
 return w
def gainfit():
 base=chooser(79)
 A=Lab(10);rng=np.random.default_rng(5130)
 def bind(q):
  j,k=q;a=bindpush(A,j,base,k)
  return a
 def jobs(g):
  obj=[]
  for j in jobs4(g,['Tempo']):
   s=case(*j)[0];p=marker(None,s)
   for k in (2,6):
    if p[k][2]>2.019:obj.append((j,k))
  return A.map(bind,obj)
 B=jobs(TRAIN);T=jobs(DEVS);print('size',len(B),len(T),flush=True)
 def batch(xs,S,extra=190):
  ws=list(lit(x,base)for x in xs)
  q=np.array(A.map(lambda t:runpush(A,t),[(s,w,extra)for w in ws for s in S])).reshape(len(xs),len(S),-1)
  f,v,s,c,g,dip,h,p,u,r,t,e,active,ok,*_=np.moveaxis(q,-1,0)
  pos=lambda a:np.maximum(a,0)
  score=145*pos(abs(v)-.022)+330*pos(abs(v)-.035)+60*abs(f)+74*r+8*pos(s-.23)+700*pos(s-.241)+7*pos(30.53-c)+2*pos(4-g)+.55*p+70*u+12*e+5*pos(.24-dip)
  return score.mean(1)+.4*score.max(1)+.002*np.mean(xs**2,(1,2)),q
 def status(q):
  a,b,s,c,g,d,h,p,u,r,*_=q.T
  return clean([len(q),sum(abs(b)>.04),abs(b).max(),abs(b).mean(),s.max(),sum(s>=.25),c.min(),g.min(),d.min(),u.max(),r.mean()])
 x=np.zeros((15,14));v=x.copy();best,data=batch(x[None],B);orig=data[0];best=best[0];win=x.copy();rec=orig
 print(status(orig),flush=True)
 for it in range(84):
  d=rng.normal(size=(9,*x.shape))*.36*.052**(it/84)
  d[:,11:]*=.20;d[:,1:10]=.46*d[:,1:10]+.30*(d[:,:9]+d[:,2:11]);d[0]=v*.61
  if it%2==0:d[2:6,:,1::7]*=.27;d[2:6,:,2::7]*=.27;d[2:6,:,5::7]*=.27
  d[:,:,6::7]*=.12
  cand=np.concatenate([x[None],x+d,x-d,win[None]])
  idx=np.unique(np.r_[np.argsort(abs(rec[:,1]))[-2:],np.argsort(rec[:,2])[-1:],rng.choice(len(B),4,False)])
  score,t=batch(cand,[B[k]for k in idx],169);o=score.argsort()
  new=.64*cand[o[0]]+.36*cand[o[:4]].mean(0);v=.53*v+new-x;x=new
  if it%3==2:
   picks=np.stack([x,cand[o[0]]])
   sv,z=batch(picks,B)
   if sv.min()<best:best=sv.min();win=picks[sv.argmin()].copy();rec=z[sv.argmin()]
   else:x=win.copy();v*=.38
  if not it or it%12==11:
   out=batch(win[None],T,356)[1][0]
   print(it,round(best,4),status(rec),status(out),round(time.time()-A.t0,2),flush=True)
   dump('fit/thrust.json',dict(config=lit(win,base)[TURBO:TURBO+218],before=orig,after=rec,dev=out,epoch=it,cost=A.stats()))
if __name__=='__main__':gainfit()
