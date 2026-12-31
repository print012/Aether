from combos import *
CUSH=14500
def configC(base,x,band,start=.40,ramp=.016,cut=.034):
 w=base.copy()
 w[CUSH]=1.
 k=CUSH+16+768*band;w[k:k+5]=[1.,start,cut,ramp,.66]
 w[k+16:k+616]=x.flatten()*.001
 return w
def selectC(A,arm,g=F,n=4,start=.4,ramp=.016):
 c=['Main','Dash','Surge'].index(arm)
 w=configC(rootpush(.68),np.zeros((5,24,5)),c,start,ramp)
 def point(j):
  a=get(A,j,'run');t=at(a.s,'race');e=end(a.s,'race')
  y=A.run(a,t-a.pos+422,w)
  idx=np.flatnonzero(y[:,149]>.00001)
  if len(idx)==0:return
  p=idx[0];return A.jump(a,a.pos+p,w),t-a.pos-p,e-a.pos-p
 return [x for x in A.map(point,[(arm,g,i,l)for i in range(n)for l in (1,-1)]) if x is not None]
def metricsC(y):
 if len(y)<113:return [9,9,9,9,10,10,40,40,-5,-10,0,0,0,1,50,80,.1,0,0,1,0]
 piv=y[52:];load=bw(y);z=load[52:];plateau=piv[:len(piv)//104*104]
 cycles=plateau.reshape(-1,104,152)
 knee=np.mean(np.ptp(cycles[:,:,20:22],axis=1))*180/np.pi if len(cycles)else 0.
 cl=100;dip=100;air=100
 for i,j in pulses(y):
  if j-i<51:continue
  k=int(y[i,2]);h=y[i:j,14+k]
  dip=min(dip,h[18:27].min()*1000)
  cl=min(cl,h.max()*1000.)
  air=min(air,np.count_nonzero(hi(y[i:j]).max(1)<5))
 steps=z[:len(z)//52*52].reshape(-1,52)
 force=steps.max(1).mean()
 ang=np.degrees(np.ptp(y[:,20:22],axis=0)).mean()
 velo=np.mean(plateau[:,5])if len(plateau)else piv[:,5].mean()
 return [slip(y).max(),np.maximum(slip(y)-.208,0.).sum()/len(y)*52,load.max(),force,np.max(np.diff(load))*200,np.mean(z*z),y[:,19].max()*1e3,piv[:,19].max()*1e3,y[:,18].min()*1000,cl,dip,air,knee,velo,np.ptp(piv[:,38])*1000,np.max(abs(y[:,58:60])),y[:,120].max(),len(y),ang,np.diff(piv[:,7]).std()*200,piv[:,25].min()]
def simC(A,arg):
 record,w,n=arg
 z=A.run(record[0],n,w)
 return metricsC(z)
def briefC(z):
 sl,e,pk,av,r,imp,p,p2,g,c,dp,ar,k,v,com,ks,d,n,ang,acc,*_=z.T
 return clean([len(z),float(sum((sl<.25)&(c>=30)&(ar>=4)&(g>=0))),sl.max(),pk.mean(),av.mean(),p.mean(),c.min(),dp.min(),ar.min(),k.mean(),v.mean(),g.min(),com.mean(),ks.max(),d.max(),acc.mean(),r.mean()])
def costC(a,ref,band):
 sl,e,pk,av,r,imp,pen,pen2,g,cl,dip,air,knee,v,com,ks,d,n,ang,acc,height=np.moveaxis(a,-1,0)
 pos=lambda x:np.maximum(x,0.)
 center=ref[13]
 risk=450.*pos(sl-[.227,.241,.241][band])+900*pos(sl-.246)+18.*e+3.2*pos(3.9-g)+8*pos(30.58-cl)+18*pos(30.04-cl)+8*pos(.34-dip)+15*pos(.04-dip)+11*pos(5-air)
 excursion=740*pos(abs(v-center)-.004)+110*abs(v-center)+.48*pos(com-ref[14]-.3)+400*pos(.69-height)
 soft=9*(pk-ref[2])+27*(av-ref[3])+.9*(pen-ref[6])+1.4*(pen2-ref[7])+.093*(r-ref[4])+2.8*(imp-ref[5])+.55*(acc-ref[19])
 mobility=1.48*(ref[12]-knee)+.46*(ref[18]-ang)+1.72*pos(ks-ref[15]-.32)
 return risk+excursion+soft+mobility+48*pos(d-.012)+100*(n<ref[17])
def vecs(rng,n,mode):
 d=rng.normal(size=(n,5,24,5))
 for _ in range(2 if mode%2 else 1):
  d=.56*d+.22*(np.roll(d,1,2)+np.roll(d,-1,2))
 d[:,:,:,:]*=[.84,1.05,.87,.17,.16]
 d[:,0]*=1.3;d[:,1:]*=.30
 if mode%4==0:d[1:6,1:]=0
 if mode%4==1:d[1:5,:,:,3:]=0
 if mode%4==2:d[1:7,:,9:19,:]*=.06
 if mode%4==3:d[1:7,:,:10,:]*=.15
 return d
def opt(arm='Main',loops=160,threads=9,rate=.94,seed=71,tag='soft',init=None,start=.4,ramp=.016):
 A=Lab(threads);rng=np.random.default_rng(seed)
 band=['Main','Dash','Surge'].index(arm)
 base=rootpush(.68)
 B=selectC(A,arm,F,8,start,ramp)
 if not B:raise ValueError(arm)
 S=[B[i]for i in [0,1,len(B)-2,len(B)-1]]
 print(arm,len(B),[(j[0].job[2:],int(j[1]))for j in B],flush=True)
 def config(x):return configC(base,x,band,start,ramp)
 def batch(xs,bank,n,ref=None):
  ws=[config(x)for x in xs]
  z=np.array(A.map(lambda t:simC(A,t),[(b,w,n)for w in ws for b in bank])).reshape(len(xs),len(bank),-1)
  if ref is None:return z
  vals=costC(z,ref,band)
  return vals.mean(1)+.32*vals.max(1)+.0008*np.mean(xs*xs,(1,2,3)),z
 x=np.zeros((5,24,5))
 nall=1040
 before=batch(x[None],B,nall)[0];print('base',briefC(before),flush=True)
 if init:x=np.load('tmp/'+init+'.npy')
 win=x.copy();v=x*0;best=1e8
 for j in range(loops):
  if j in [0,int(.45*loops),int(.78*loops)]:
   n=312 if not j else (520 if j<int(.78*loops)else 728)
   ref=batch(np.zeros_like(x)[None],S,n)[0].mean(0);best,record=batch(win[None],S,n,ref);best=best[0];x=win.copy();v*=.33
  amp=rate*.048**(j/loops)
  d=vecs(rng,12,j)*amp
  d[0]=v*.72
  if j%3==0:d[1]=win*.06
  pop=np.concatenate([x[None],x+d,x-d,win[None]],0)
  ids=[j%2,3-j%2]
  f,z=batch(pop,[S[i]for i in ids],n,ref)
  order=f.argsort();new=.45*pop[order[0]]+.55*np.mean(pop[order[:5]],0)
  v=.68*v+new-x;x=new
  if j%2==1 or j==loops-1:
   choices=np.stack([x,pop[order[0]]])
   f,q=batch(choices,S,n,ref)
   if f.min()<best:
    best=f.min();win=choices[f.argmin()].copy();record=q[f.argmin()]
   elif j%4==3:
    x=win.copy();v*=.3
  if j%16==15 or j==loops-1 or j==5:
   vals=batch(win[None],B,nall)[0]
   print(j,round(float(best),3),briefC(vals),round(time.time()-A.t0,2),flush=True)
   k=CUSH+16+band*768
   dump('fit/'+tag+'.json',dict(name=tag,band=band,config=config(win)[k:k+768],epoch=j,values=vals,initial=before,cost=A.stats()))
   np.save('tmp/'+tag+'_'+str(j)+'.npy',win)
if __name__=='__main__':opt(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),sys.argv[6])
