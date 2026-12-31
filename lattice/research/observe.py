from lab4 import *
def path4(j):return D/'tmp'/(key(j)+'.npz')
def run():
 A=Lab(14);ts=time.time()
 items=[(a,F,i,l)for a,i,l in [('Legacy',0,1),('Main',0,1),('Tempo',1,1),('Hard',12,1),('Hard',15,-1),('Lane',9,-1),('Hard',9,-1),('Tempo',12,-1),('Walk',6,1),('Walk',9,-1),('Surge',1,1),('Dash',1,-1),('Walk',14,-1),('Hard',0,1),('Hard',11,-1),('Hard',13,1),('Lane',11,1),('Lane',13,1),('Lane',15,1),('Tempo',14,-1),('Legacy',2,-1),('Legacy',4,1),('Walk',1,-1)]]
 def proc(j):
  p=path4(j)
  if p.exists():return
  a=A.point(j)
  y=A.run(a,mode=2)
  np.savez(p,y=y.astype('f'))
  print(key(j),len(y),np.argmax(slip(y)),round(slip(y).max(),3),round(time.time()-ts,2),flush=True)
 A.map(proc,items);print(A.stats())
def load4(a,i=0,l=1,g=F):
 j=a,g,i,l
 return np.load(path4(j))['y'].astype('d')
def steps(y):
 z=(y[1:,1]<y[:-1,1]-.15)|(y[1:,2]!=y[:-1,2])|(y[1:,0]!=y[:-1,0])
 p=np.r_[0,np.where(z)[0]+1,len(y)]
 return [(i,j,int(y[i,0]))for i,j in zip(p,p[1:])]
def features(y,t1,t2):
 print('time, id, lead, v0, v1, omega, maxSlip, peakIdx, loadPeak, minimumGap, foot heights, lateral, forward')
 for i,j,k in steps(y):
  if i<t1 or i>=t2:continue
  z=y[i:j]
  print(i,k,int(y[i,2]),'%.3f %.3f %.4f %.4f %d %.2f %.1f %.1f %.1f %.3f %.3f'%(y[i,3],y[i,4],y[i,69],slip(z).max(),slip(z).argmax(),bw(z).max(),1000*z[:,18].min(),1000*z[:,14].max(),1000*z[:,15].max(),np.mean(z[:,6]),np.mean(z[:,5])))
def showslip(y,center=None,start=-12,stop=10,n=1):
 t=slip(y).argmax()if center is None else center
 print('t id phase lead FL FR slL slR preL preR hL hR geom force vz vy kneeL kneeR ankleL ankleR')
 report(y,0,(0,1,2,8,9,10,11,12,13,14,15,33,34,35,36,20,21,56,57),max(0,t+start),min(len(y),t+stop),n)
def swing(y,side=0):
 idx=np.flatnonzero(y[:,50]>.02)[0]
 air=hi(y)[:,side]<5
 out=[]
 for a,b in chunks(air):
  if b-a<4 or b<=idx:continue
  out.append((a,b))
 return out
def planted(y):
 z=[]
 for i in [0,1]:
  times=swing(y,i)
  for j,(a,b)in enumerate(times):
   end=times[j+1][0] if j<len(times)-1 else len(y)
   sl=np.maximum(y[b:end,10+i],y[b:end,12+i])
   if not len(sl):continue
   z.append([int(a),int(b),int(end),i,sl.sum()*5,sl.max(),int(sl.argmax())])
 return sorted(z)
if __name__=='__main__':run()
