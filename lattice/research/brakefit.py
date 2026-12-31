from points4 import *
def sigmoid(a):return np.minimum(np.maximum(a,0.),1.)
def brake(amt,strong=None):
 w=zeros();w[128]=1
 if strong is None:strong=amt
 w[[132,133]]=amt;w[[532,533]]=strong
 return w
def bank(A,g,arms=('Legacy','Walk'),ix=range(16),one=False):
 jobs=[(a,g,i,l)for a in arms for i in ix for l in ((1-2*(i%2),)if one else (1,-1))]
 def snap(j):
  q=get(A,j,'stop')
  return A.jump(q,at(q.s,'stop')-66)
 return A.map(snap,jobs)
def bstats(y):
 sl=np.maximum(y[:,10:12],y[:,12:14]);p=hi(y);roll=[0.]
 clearance=[];lift=[];fail=0;tfirst=0
 flights=(p.max(1)<5).sum()
 for i in (0,1):
  swings=[(a,b)for a,b in chunks(p[:,i]<5.)if b-a>=4 and a>0]
  for j,(a,b)in enumerate(swings):
   if b>=len(y)-2:continue
   c=swings[j+1][0]if j+1<len(swings)else len(y)
   if b<40:continue
   roll.append(sl[b:c,i].sum()*5)
   if b>65:
    clearance.append(y[a:b,14+i].max()*1e3)
    lift.append((y[a:b,16+i].max()-y[max(0,a-15),16+i].min())*1000)
  if not swings and p[:,i].min()<5:fail+=1
 for i in (0,1):
  starts=[a for a,b in chunks(p[:,i]<5)if b-a>=4 and a>0]
  if len(starts)>2:fail+=1
  for c in (8,40):
   if len([a for a,b in chunks(y[:,c+i]<5)if b-a>=4 and a>0])!=len(starts):fail+=1
 return [max(roll),sl[55:].max(),bw(y)[55:].max(),min(clearance,default=0.),min(lift,default=0.),y[:,18].min()*1000,y[:,19].max()*1e3,fail+int(flights!=0),abs(y[-28:,5:8]).max(),y[:,120].max()]
def simulate(A,arg,n=590):
 q,w=arg;z=A.run(q,n,w)
 if len(z)!=n:return [99,9,8,0,0,-8,30,1,8,8]
 return bstats(z)
def screen():
 A=Lab(12);B=bank(A,F)
 ws=[zeros()]+[brake(amt,b)for amt in (0.,.45,1.)for b in (.25,.5,.75,1.)]
 out=np.array(A.map(lambda v:simulate(A,v),[(q,w)for w in ws for q in B])).reshape(len(ws),2,32,-1)
 for ib,f in enumerate(['Legacy','Walk']):
  print(f,'pre  stop   roll(max avg nbad) slip(max nbad) impact  clear  lift  gap pen faults vmax delta',flush=True)
  for w,buf in zip(ws,out[:,ib]):
   r,s,p,c,h,g,d,b,v,m=buf.T
   print(w[132],w[532],*np.round([max(r),np.mean(r),sum(r>=50),max(s),sum(s>=.25),max(p),min(c),min(h),min(g),max(d),sum(b>0),max(v),max(m)],4),flush=True)
 dump('fit/brakescreen.json',dict(cost=A.stats(),samples=out))
if __name__=='__main__'and 'screen'in sys.argv:screen()
