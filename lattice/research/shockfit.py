from integrate4 import *
def restorew(scale=.42,gain=.88,z=.72):
 w=level4(sm=scale,gain=gain)
 w[EDGE+16+4]=z
 return w
def tighten(name,epochs,pool,seed=1223):
 rng=np.random.default_rng(seed);A=Lab(pool);base=restorew()
 impulses=[(37+j*5,amp,ang) for amp in [14.,24.,30.]for j,ang in enumerate([0,180,180,0,0,180,0,180,0,180])]
 expanded=[(18+7*j,a,theta)for a in [11.,18.,26.,30.] for theta in [0.,180.]for j in range(12)]
 q=mid(A,('Main',F,1,-1),base)
 # Reuse physical correction weights, fit small signed impulse responses.
 def model(x):
  out=base.copy()
  out[REC+16:REC+1168]=.001*x.ravel()[:1152]
  out[EDGE+32:EDGE+512]+=.00032*x.ravel()[1152:]
  return out
 def batch(arr,specs,n):
  traces=[pulse(a,b,c,n)for a,b,c in specs]
  ws=list(map(model,arr))
  stats=np.array(A.map(lambda t:edgeSim(A,t),[(q,w,z)for w in ws for z in traces])).reshape(len(ws),len(traces),-1)
  a,s,l,k,e,pk,cl,h,ht,off,g,dip,f,d,com,act,_,_=np.moveaxis(stats,-1,0)
  p=lambda x:np.maximum(0,x)
  score=2.4*np.log1p(p(s-.225)*50)+3.2*(s>.249)+1.65*k+58*e+.44*p(pk-2.41)+.4*p(d-9.4)+8.*p(h+.06)+4.5*ht+6.*p(30.5-cl)+12.*p(30.05-cl)+3*p(2.-g)+3*p(1.-dip)+8*p(5.-f)+140*p(act-.017)+55*p(l-.232)+300.*(a<n)
  return score.mean(1)+.105*score.max(1)+.004*(arr**2).mean(1),stats
 x=np.zeros(1152+480);win=x.copy();v=x.copy()
 sc,before=batch(x[None],expanded,442)
 print('initial',statE(before[0]),flush=True)
 def status(s):
  return [int(sum((sub[:,1]<.25)&(sub[:,6]>=30)&(sub[:,10]>=0)))for sub in np.split(s,4)]
 best,r=batch(x[None],impulses,232);best=best[0];rec=r[0]
 for j in range(epochs):
  d=right_noise(rng,8,j)
  d[:,[1,4,6]]=0.
  c=rng.normal(size=(8,8,10,6))*.64
  c[:,:,1:-1]=c[:,:,1:-1]*.55+.25*(c[:,:,2:]+c[:,:,:-2])
  if j%3==1:c*=0.
  if j%3==2:d[3:]*=0.
  z=np.concatenate([d.reshape(8,-1),c.reshape(8,-1)],1)*.36*.080**(j/epochs);z[0]=v*.75
  cand=np.vstack([x,x+z,x-z,win])
  use=rng.choice(len(impulses),6,False)
  chosen=[impulses[k]for k in use]+[(int(rng.integers(16,99)),rng.uniform(17.,31.),rng.choice([0,180]))for _ in range(3)]
  f,t=batch(cand,chosen,232)
  ids=f.argsort();new=.57*cand[ids[0]]+.43*cand[ids[:4]].mean(0);v=.56*v+new-x;x=new
  if j%3==2 or j==epochs-1:
   picks=np.stack([x,cand[ids[0]]])
   s1,z1=batch(picks,impulses,232)
   if s1.min()<best:
    h=s1.argmin();win=picks[h].copy();best=s1[h];rec=z1[h]
   else:x=win.copy();v*=.38
  if j%10==9 or not j or j==epochs-1:
   f,rep=batch(win[None],expanded,442)
   print(j,round(float(best),3),round(float(f[0]),3),status(rep[0]),statE(rep[0]),round(time.time()-A.t0,1),flush=True)
   dump('fit/'+name+'.json',dict(z=win,stats=A.stats(),epoch=j,score=f[0],before=before[0],after=rep[0],params=model(win)[REC:REC+1168],edge=model(win)[EDGE:EDGE+528]))
   np.save(f'tmp/{name}{j}.npy',win)
if __name__=='__main__':tighten(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
