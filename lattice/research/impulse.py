from candidate import *
BAL=18800
def pulse(t0,amp,theta,n,duration=16):
 push=np.zeros((n,3))
 theta=np.radians(theta)
 push[t0:t0+duration]=amp*(1.-np.cos(2*np.pi*(.5+np.arange(duration))/duration))[:,None]*np.array([np.cos(theta),0.,np.sin(theta)])
 return push
def sense():
 w=v2()
 w[BAL]=1.
 return w
def mid(A,j,w=None):
 q=get(A,j,'run')
 return A.jump(q,at(q.s,'race')+360,sense() if w is None else w)
def sniff():
 A=Lab(1);w=sense();a=mid(A,('Main',F,1,1),w)
 q=pulse(80,20,30,402)
 z=A.run(a,len(q),w,im=3,pulse=q)[:,64:96]
 print('mass',A.m.body_subtreemass[1])
 print('nominal',np.percentile(abs(z[:80,4:6]),[50,90,99,100],axis=0))
 print('after',np.percentile(abs(z[107:,4:6]),[50,90,99,100],axis=0))
 for j in range(78,101):print(j,np.round(z[j,:6],5),np.round(q[j,::2]*.005,4))
def map_shocks(A,cases,ws,levels,angles,n,mem=None):
 def sim(t):
  w,amp,theta,a,begin=t
  xt=pulse(begin,amp,theta,n)if amp else None
  y=A.run(a,n,w,pulse=xt,mem=mem)
  pre=y[:begin]
  sl=slip(y);q=y[begin+16:]
  late=q[-200:]
  if len(q)<220:return [len(y),9.,0,0,9,0,9,0,9,9,9]
  c=moments(y)
  return [len(y),sl.max(),y[:,18].min()*1e3,min(c[0:2]),slip(late).max(),late[:,5].mean(),abs(late[:,6]).max(),c[3],np.max(abs(y[:,150:152])),abs(y[:,6]).max(),bw(y).max()]
 return np.array(A.map(sim,[(w,amp,angle,a,t)for w in ws for amp in levels for angle in angles for a,t in cases])).reshape(len(ws),len(levels),len(angles),len(cases),-1)
def report_shock(x,n):
 k,s,g,c,r,v,l,trips,imu,h,b=x.reshape(-1,x.shape[-1]).T
 return clean([len(k),sum(k==n),sum((k==n)&(r<.25)&(abs(v-1.818)<.04)&(l<.24)),sum((k==n)&(s<.25)&(g>=0)&(c>=30)&(trips==0)),sum(s<.25),sum(g<0),sum(c<30),np.median(s),np.median(r),max(imu),max(h)])
def pilot():
 A=Lab(8);w=sense();a=mid(A,('Main',F,1,1),w)
 levels=[0,3,6,10,15,20,24,30,40,50,70,95]
 angles=[0,180,90,-90];n=782;cases=[(a,t)for t in range(35,139,8)]
 q=map_shocks(A,cases,[w],levels,angles,n)[0]
 for amp,u in zip(levels,q):
  print(amp,report_shock(u[:2],n),report_shock(u[2:],n),flush=True)
 dump('fit/shockPilot.json',dict(levels=levels,angles=angles,n=n,results=q,cost=A.stats()))
if __name__=='__main__':
 if 'sniff'in sys.argv:sniff()
 if 'pilot'in sys.argv:pilot()
