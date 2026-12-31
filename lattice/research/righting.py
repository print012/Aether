from impulse import *
REC=19000
def reconfig(base,par,start=.166,end=.235,fade=.978,gate=.50):
 z=base.copy();z[BAL]=1.
 z[REC:REC+5]=[1.,start,end,fade,gate];z[REC+16:REC+1168]=par.ravel()*.001
 return z
def normalize(w):
 return w[REC+16:REC+1168].reshape(8,24,6)*1000.
def trial_metrics(y,begin,n):
 if len(y)<n or len(y)<100:
  return np.array([len(y),8.,6.,4.,6.,8.,4.,-100.,0.,5,0.,0.,8.,8.,10.,.5,.3,1,4,8])
 z=y[begin:];sl=slip(z);late=sl[-85:]
 early=np.maximum(sl[:164]-.235,0.)
 height=[];dip=[];fl=[];feet=[]
 for i,j in pulses(z):
  if j-i<50:continue
  side=int(z[i,2]);h=z[i:j,14+side]*1000
  height.append(h.max());dip.append(h[18:27].min())
  fl.append(np.sum(np.maximum(z[i:j,8:10],z[i:j,40:42]).max(1)<5))
  feet.append(abs(z[i:j,6].mean()))
 p=bw(z)
 return np.array([len(y),sl.max(),late.max(),early.sum(),np.mean(np.maximum(sl-.226,0.))*52,np.sum(sl>=.25),np.sum(late>=.25),z[:,18].min()*1000,
    min(height,default=0.),np.max(abs(z[:,6])),min(dip,default=0.),min(fl,default=0.),p.max(),np.max(abs(z[-88:,6])),z[:,19].max()*1e3,z[:,120].max(),abs(z[-104:,5].mean()-1.818),z[:,142].max(),np.abs(z[-52:,6].mean()),z[:104,6].std()])
def roll(A,spec,w0,ms=None):
 q,j,n,wind=spec
 y=A.run(q,n,w0,pulse=wind,mem=ms)
 return trial_metrics(y,j,n)
def right_cost(scores,amp,n):
 duration,s,ls,es,avg,above,late,gap,cl,vel,dip,flying,force,lv,depth,mag,drift,activation,deviation,acc=np.moveaxis(scores,-1,0)
 pos=lambda x:np.maximum(x,0.)
 q=np.abs(amp)
 live=3.*np.log1p(44.*pos(s-.231))+24.*pos(s-.246)+.68*above+4.*es+14.*avg+4.*(s>=.25)
 end=27*pos(ls-.224)+2.6*late+20.*deviation+12.*pos(lv-.055)+72.*pos(drift-.021)
 contact=2.*pos(2.-gap)+3.*pos(.3-gap)+6.*pos(30.7-cl)+15.*pos(30.-cl)+8*pos(.35-dip)+7*pos(5-flying)
 stab=450*pos((n-duration)/n)+4.*pos(force-2.59)+1.3*pos(depth-10.55)+14*pos(vel-.14)+12*mag
 return live+end+contact+stab
def summaryR(z,amt=0.):
 a=z.reshape(-1,z.shape[-1])
 n,s,ls,e,avg,k,l,gap,c,v,dip,fl,p,vl,pn,mag,drift,act,dev,acc=a.T
 return clean([len(a),sum((s<.25)&(gap>=0)&(c>=30.)&(fl>=4)),sum(ls>=.25),sum(s>=.25),sum(c<30),sum(gap<0),s.mean(),ls.mean(),p.mean(),c.min(),gap.min(),mag.max(),act.mean()])
def right_noise(rng,n,j):
 z=rng.normal(size=(n,8,24,6))
 z*=np.array([1.,.65,.63,.48,.35,.44,.35,.19])[None,:,None,None]
 for i in range(2):
  z=z*.57+.215*(np.roll(z,1,axis=2)+np.roll(z,-1,axis=2))
 if j%4==0:
  z[:4]=np.repeat(z[:4,:,5:6],24,axis=2)
 elif j%4==1:
  z[2:6,:,:,0::3]*=.15;z[2:6,:,:,4]*=.14
 elif j%4==2:
  z[1:6,:,7:21]*=.09
 if j%3==0:z[3:7,:4,:]*=.0
 return z
def make_wind(state,tick,amp,theta,dur):
 return (state,tick,tick+dur,pulse(tick,amp,theta,tick+dur))
def righting(tag,loops,pool,rate,seed,base=None,init=None):
 A=Lab(pool);rng=np.random.default_rng(seed)
 if base is None:base=v2(sm=False)
 x=np.zeros((8,24,6)) if init is None else normalize(init)
 def write(x):return reconfig(base,x)
 a=mid(A,('Main',F,0,1),write(np.zeros_like(x)))
 def batch(xs,tx,n):
  B=[make_wind(a,*t,n)for t in tx]
  Q=np.stack(A.map(lambda t:roll(A,*t),[(b,write(x))for x in xs for b in B])).reshape(len(xs),len(B),-1)
  costs=right_cost(Q,np.array([t[1] for t in tx]),n+np.array([t[0]for t in tx]))
  return costs.mean(1)+.15*costs.max(1)+.001*(xs**2).mean((1,2,3)),Q
 B=[(36+i*7,amp,angle)for amp in [10.,19.,31.]for angle in [0,180]for i in range(7)]
 S=[(30+i*7,amp,angle)for i,amp,angle in [(0,15.,0),(1,24.,180),(2,16.,0),(3,15.,180),(4,21.,0),(5,14.,180),(6,25.,0),(7,12.,180),(8,19.,180),(9,20.,0),(11,28.,180),(12,16.,0),(13,12.,180),(14,26.,0)]]
 _,orig=batch(x[None],B,475);print('before',summaryR(orig[0]),flush=True)
 win=x.copy();v=x*0
 for j in range(loops):
  if j in (0,int(loops*.56)):
   n=198 if j==0 else 318
   best,ref=batch(win[None],S,n);best=best[0];ref=ref[0];v*=.1
  d=right_noise(rng,9,j)*rate*.087**(j/loops)
  d[0]=v*.86
  cand=np.concatenate([x[None],x+d,x-d,win[None]],0)
  tx=[S[k]for k in rng.choice(len(S),5,False)]
  tx.extend([(int(rng.integers(18,123)),rng.uniform(7.,31.),rng.choice([0,180]))for _ in range(3)])
  f,buf=batch(cand,tx,n)
  o=f.argsort();new=.63*cand[o[0]]+.37*np.mean(cand[o[:4]],0);v=.51*v+new-x;x=new
  if j%3==2 or j==loops-1:
   picks=np.stack([cand[o[0]],x])
   f,z=batch(picks,S,n)
   if f.min()<best:
    k=f.argmin();best=f[k];win=picks[k].copy();ref=z[k]
   else:x=win.copy();v*=.47
  if j%12==11 or j==0 or j==loops-1:
   whole,expanded=batch(win[None],B,475)
   print(tag,j,round(best,2),round(whole[0],2),summaryR(expanded[0]),round(time.time()-A.t0,1),flush=True)
   dump('fit/'+tag+'.json',dict(epoch=j,energy=whole[0],before=orig[0],after=expanded[0],config=write(win)[REC:REC+1168],cost=A.stats()))
   np.save('tmp/'+tag+'_'+str(j)+'.npy',win)
if __name__=='__main__':righting(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]))
