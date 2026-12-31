from harden import *
from assembly import *
def train():
 A=Lab(9);rng=np.random.default_rng(8173);base=v2(sm=False)
 inp=[q for q in read('fit/support.json')['rows']if q['file']]
 inp.sort(key=lambda x:-x['peak']);B=A.map(lambda j:loadJob(A,j),inp)
 add=read('fit/slipbank0.json')['cases']
 old=sorted([a for a in add if a['job'][0]!='Legacy'and .712<a['v0']<.747],key=lambda t:-t['peak'])
 for q in old[:12]:
  u=A.point(q['job'][:4],samples_ach(q['job']));pt=q['t']-108
  p=A.jump(u,pt,base)
  y=A.run(p,130,base)
  ix=np.flatnonzero((abs(y[:,3]-.728)<.001)&(y[:,1]==0.)&(y[:,68]>.04))
  if len(ix):B.append(A.jump(p,p.pos+ix[0],base))
 print('bank',len(B),flush=True)
 k=13516;ix=np.r_[1,2,4,5,6,12:54]+k
 std=np.r_[.012,4.,15.,.043,.026,np.full(42,.0016)]
 def code(x):
  w=base.copy();w[ix]+=x*std
  w[k+1]=np.clip(w[k+1],.084,.195);w[k+2]=np.clip(w[k+2],8,64);w[k+4]=np.clip(w[k+4],20,200);w[k+5]=np.clip(w[k+5],.18,.61);w[k+6]=np.clip(w[k+6],0,.12)
  return w
 def batch(xs,T):
  ws=list(map(code,xs));q=np.stack(A.map(lambda t:scored(A,*t,205),[(a,w) for w in ws for a in T])).reshape(len(xs),len(T),-1)
  s,e,r,c,h,g,p,u,v,f=np.moveaxis(q,-1,0)
  pos=lambda a:np.maximum(0.,a)
  z=125*pos(s-.211)+420*pos(s-.238)+45*e+.45*pos(r-45)+.4*p+24*u+.5*pos(4-g)+12*f
  return z.mean(1)+.32*z.max(1)+.014*np.mean(xs**2,1),q
 x=np.zeros(len(ix));v=x.copy();win=x.copy()
 best,z=batch(x[None],B);best=best[0];orig=rec=z[0]
 def say(i):
  print(i,round(time.time()-A.t0,2),round(float(best),3),clean([sum(rec[:,0]>=.25),rec[:,0].max(),rec[:,0].mean(),rec[:,7].max()]),flush=True)
  dump('fit/hardened.json',dict(epoch=i,cost=A.stats(),weights=code(win)[k:k+64],before=orig,after=rec))
 say(-1)
 for i in range(85):
  d=rng.normal(size=(9,len(ix)))*.69*.048**(i/85);d[0]=v*.65
  pop=np.vstack([x,x+d,x-d,win]);key=np.unique(np.r_[np.argsort(rec[:,0])[-5:],rng.choice(len(B),6,False)])
  f,z=batch(pop,[B[a]for a in key]);o=f.argsort();new=.62*pop[o[0]]+.38*pop[o[:4]].mean(0);v=.58*v+new-x;x=new
  if i%3==0:
   finalists=np.stack([x,pop[o[0]]]);h,q=batch(finalists,B)
   if min(h)<best:
    j=h.argmin();best=h[j];win=finalists[j].copy();rec=q[j]
   else:x=win.copy();v*=.45
   if i%12==0:say(i)
if __name__=='__main__':train()
