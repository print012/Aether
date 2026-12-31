from curvefit import *
def marker(a,s):
 t=at(s,'race');return [(t+p['start']*4,t+p['end']*4,float(p['speed']))for p in s['pacing']]
def pushparams(x,base=None):
 if base is None:base=mix0()
 w=base.copy()
 w[1400:1406]=[1.,-.003,.032,1.76,.11,.70]
 w[1408:1618]=np.ravel(x)*.001
 return w
def bindpush(A,j,base,which=4):
 a=get(A,j,'run');p=marker(a,a.s);t,b,v=p[which]
 q=A.jump(a,t-165,base)
 off=t-q.pos;length=b-q.pos
 return q,off,length,v,p[2][2]
def runpush(A,t):
 arg,w,extra=t;q,j,k,v,up=arg
 n=k+extra
 z=A.run(q,n,w)
 if len(z)!=n:return [5,9,6,0,0,0,-8,9,9,9,9,9,0,0,9,9]
 u=z[j:k,5];cmd=z[:,50]
 c,g=100.,100.
 for a,b in pulses(z):
  if b-a<47:continue
  side=int(z[a,2]);c=min(c,z[a:b,14+side].max()*1000)
  g=min(g,z[a+19:a+27,14+side].min()*1000)
 e=slip(z)
 hi=(z[-104:,5]-cmd[-104:]).mean()
 t0=np.convolve(z[:,5]-cmd,np.ones(52)/52,'valid')
 return [u.mean()-v,u[-60:].mean()-v,e.max(),c,z[:,18].min()*1000,g,hi,bw(z).max(),z[:,120].max(),np.mean((z[:,5]-cmd)**2)**.5,np.sqrt(np.mean(t0*t0)),np.sum(np.maximum(e-.219,0)),np.max(z[:,147]),np.all(np.isfinite(u)),t0.min(),t0.max()]
def objective(p):
 first,end,sl,cl,gap,toe,hi,load,delta,rmse,track,e,d,_,lo,up=np.moveaxis(p,-1,0)
 sharp=lambda z:np.sqrt(z*z+.000009)-.003
 pos=lambda z:np.maximum(0,z)
 return (176.*sharp(first-.002)+245.*sharp(end-.002)+
         235*pos(sl-.233)+230*pos(sl-.245)+
         2.6*pos(30.7-cl)+1.2*pos(3.5-gap)+4.*pos(.22-toe)+
         1.1*pos(load-2.46)+40*pos(delta-.009)+
         52*rmse+100*track+2.*e+20.*pos(-lo-.047)+38.*pos(up-.058))
def solve(scale=.8,n=84,jobs=9,name='push'):
 A=Lab(jobs);rng=np.random.default_rng(4916);w0=mix0()
 def pick(cases):
  return A.map(lambda j:bindpush(A,j,w0),cases)
 B=pick(jobs4([F,F2],['Tempo']))
 def status(x):
  f,end,sl,cl,gap,toe,hi,load,d,rm,tr,e,_,ok,*_=x.T
  return clean([end.mean(),end.max(),end.min(),f.mean(),sum(end>.018),sl.max(),sum(sl>=.25),cl.min(),gap.min(),load.max(),rm.mean(),tr.mean(),d.max()])
 def batch(xs,bank,extra=105):
  cand=[pushparams(x,w0)for x in xs]
  val=np.array(A.map(lambda a:runpush(A,a),[(q,w,extra)for w in cand for q in bank])).reshape(len(cand),len(bank),-1)
  score=objective(val);return score.mean(1)+.22*score.max(1)+.011*(xs**2).mean((1,2)),val
 x=np.zeros((15,14))
 _,before=batch(x[None],B,336)
 print('before',status(before[0]),flush=True)
 sel=np.r_[0:len(B)]
 hard=np.argsort(before[0,:,1]);idx=np.unique(np.r_[hard[np.linspace(0,len(hard)-1,14).astype(int)],0,3,32,35])
 S=[B[i]for i in idx]
 best,q=batch(x[None],S);best=best[0];win=x.copy();rec=q[0];v=x.copy()
 for j in range(n):
  amp=scale*.056**(j/n)
  d=rng.normal(size=(10,*x.shape))
  d[:,1:10]=.49*d[:,1:10]+.24*(d[:,:9]+d[:,2:11]);d[:,11:]*=.22
  d[:, :,1::7]*=.44;d[:,:,2::7]*=.3;d[:,:,5::7]*=.24;d[:,:,6::7]*=.06
  if j%3==0:
   d[1:5,0:11]=np.repeat(rng.normal(size=(4,1,14))*.55,11,axis=1)
  if j%3==1:d[1:7,:,:7]=0
  d*=amp;d[0]=v*.76
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  batchid=np.unique(np.r_[np.argsort(objective(rec))[-2:],rng.choice(len(S),4,False)])
  score,r=batch(pop,[S[i]for i in batchid]);ids=np.argsort(score)
  new=.49*pop[ids[0]]+.51*pop[ids[:5]].mean(0);v=.52*v+new-x;x=new
  if j%3==2 or j==n-1:
   finalists=np.stack([x,pop[ids[0]]])
   v0,scores=batch(finalists,S)
   if min(v0)<best:
    m=np.argmin(v0);win=finalists[m].copy();best=v0[m];rec=scores[m]
   else:x=win.copy();v*=.4
  if j==0 or j%8==7 or j==n-1:
   val=batch(win[None],B,336)[1][0]
   print(name,j,round(time.time()-A.t0,2),round(best,3),status(val),flush=True)
   dump('fit/'+name+'.json',dict(config=pushparams(win,w0)[1400:1618],epoch=j,values=val,before=before[0],cost=A.stats()))
   np.save('tmp/'+name+'_'+str(j)+'.npy',win)
if __name__=='__main__':solve(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
