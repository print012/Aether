from righting import *
EDGE=20600
def edgeparam(w,x,band=0,trigger=1.,minimum=.70,angular=1.):
 out=w.copy();out[EDGE]=1.;p=EDGE+16+512*band
 out[p:p+4]=[1.,minimum,angular,trigger];out[p+16:p+496]=x.ravel()*.001
 return out
def readyR(softgain=0.,recover=None):
 w=v2(sm=False)
 if softgain:w=soft(w,'Main',164,softgain)
 w[BAL]=1.;w[REC:REC+5]=[1.,.148,.21,.982,.56]
 if recover:
  w[REC+16:REC+1168]=np.array(read('fit/right.json')['config'][16:])*recover
 return w
def edgeSim(A,job):
 q,w,press=job
 y=A.run(q,len(press),w,pulse=press)
 if len(y)<130:return [len(y),9.,6.,99,8,30,0,90,90,90,-6,0,0,90,30,0,0,0]
 load=bw(y)
 ii=np.where(abs(y[:,1]-23/52)<.0001)[0]
 h=y[ii,143];o=abs(y[ii,144])
 miss=h+o
 slips=slip(y)
 cycles=[]
 for t in ii:
  if t>23 and t+28<len(y):
   z=y[t-23:t+29];s=int(y[t,2])
   cycles.append([z[:,14+s].max()*1000.,z[18:27,14+s].min()*1000.,(hi(z).max(1)<5.).sum(),z[:,18].min()*1000.,np.ptp(z[:,38])*1e3])
 if not cycles:return [len(y),9.,6.,99,8,30,0,90,90,90,-6,0,0,90,30,0,0,0]
 c,dip,f,g,com=np.array(cycles).T
 return [len(y),slips.max(),slips[-90:].max(),np.sum(slips>=.25),np.maximum(slips-.227,0).sum(),load.max(),c.min(),miss.max(),np.maximum(miss+.10,0.).sum(),o.mean(),g.min(),dip.min(),f.min(),y[:,19].max()*1000,com.mean(),y[:,120].max(),np.mean(1.*(miss>0)),np.max(y[:,142])]
def cost(y,t):
 n,s,l,num,e,p,c,h,ht,o,g,d,f,pen,b,act,miss,r=np.moveaxis(y,-1,0)
 pos=lambda a:np.maximum(a,0.)
 return (3.3*np.log1p(24*pos(s-.218))+120*pos(s-.24)+5*pos(l-.222)+.65*num+12*e
 + 1.9*pos(p-2.36)+8*pos(c-30.6)*0+7*pos(30.6-c)+.76*p+6.*pos(h+.105)+3.5*ht+.76*o+2*pos(2-g)
 +2.5*pos(.12-d)+8*pos(5-f)+.39*pos(pen-10.0)+17.*act+16.*miss+210*(n<t))
def statE(z):
 n,s,l,num,e,p,c,h,ht,o,g,d,f,pen,b,act,miss,r=z.T
 return clean([len(s),sum((s<.25)&(c>=30)&(g>=0)),sum(h>0),s.mean(),s.max(),p.mean(),c.min(),h.max(),o.mean(),g.min(),d.min(),act.max(),r.mean()])
def train(tag,jobs,epochs,gain,trig,softgain,seed):
 A=Lab(jobs);rng=np.random.default_rng(seed)
 base=readyR(softgain)
 def weights(x):return edgeparam(base,x,trigger=trig)
 x=np.zeros((8,10,6))
 q=mid(A,('Main',F,0,1),base)
 def batch(xs,specs,n=232):
  signals=[pulse(a,b,c,n)for a,b,c in specs]
  candidates=list(map(weights,xs))
  vals=np.array(A.map(lambda t:edgeSim(A,t),[(q,w,b)for w in candidates for b in signals])).reshape(len(candidates),len(signals),-1)
  loss=cost(vals,n)
  return loss.mean(1)+.23*loss.max(1)+np.mean(xs*xs,(1,2,3))*.002,vals
 train=[(22+j*7,amp,ang)for ang in [0,180]for j,amp in enumerate([16,21,13,15,8,13,20,15])]
 expanded=[(17+j*8,amp,ang)for ang in (0,180)for amp in [6,15,25]for j in range(7)]
 if not trig:train+=[(20,0.,0)]
 best,arr=batch(x[None],train);best=best[0]
 origin=batch(x[None],expanded,452)[1][0]
 print('original',tag,statE(origin),flush=True)
 v=x*0;win=x.copy()
 for it in range(epochs):
  n=232
  d=rng.normal(size=(8,*x.shape))
  d[:,:,1:9,:]=d[:,:,1:9,:]*.55+.29*(d[:,:,:8,:]+d[:,:,2:10,:])
  d*=np.array([.85,.36,.52,.45,.26,.16,.29,.29])[None,:,None,None]
  d*=np.array([.47,.6,.75,.53,.68,1.])[None,None,None,:]
  d*=gain*.070**(it/epochs)
  if it%3==0:d[2:6,:,:,:5]*=.07
  if it%3==1:d[2:6,:,:,[1,2,5]]*=.1
  d[0]=v*.75
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  subset=[train[i]for i in rng.choice(len(train),5,False)]
  subset+=[(int(rng.integers(16,97)),rng.uniform(6,24),rng.choice([0,180]))for _ in range(2)]
  s,q0=batch(pop,subset,n);order=s.argsort()
  new=.57*pop[order[0]]+.43*pop[order[:4]].mean(0)
  v=.5*v+new-x;x=new
  if it%3==2 or it==epochs-1:
   pairs=np.stack([x,pop[order[0]]]);loss,z=batch(pairs,train,n)
   if loss.min()<best:
    i=int(loss.argmin());win=pairs[i].copy();best=loss[i]
   else:x=win.copy();v*=.42
  if not it or it%12==11 or it==epochs-1:
   score,z=batch(win[None],expanded,452)
   print(it,round(best,3),round(score[0],3),statE(z[0]),round(time.time()-A.t0,2),flush=True)
   dump('fit/'+tag+'.json',dict(cost=A.stats(),before=origin,after=z[0],epoch=it,trigger=trig,soft=softgain,config=weights(win)[EDGE+16:EDGE+528]))
   np.save('tmp/'+tag+str(it)+'.npy',win)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]),int(sys.argv[7]))
