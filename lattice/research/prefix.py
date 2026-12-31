from observe import *
from points4 import *
def initial_score(y,cmax=4):
 L=hi(y);times=[];clocks=[]
 idx=np.flatnonzero(y[:,50]>.02)
 t0=idx[0]if len(idx)else -1
 for side in (0,1):
  counts=[]
  for k in (8,40,0):
   h=y[:,k+side]if k else L[:,side]
   q=[(int(i),int(j-i)) for i,j in chunks(h<5)if j-i>=4 and j>t0 and j!=len(h)]
   counts.append(q)
   if cmax:
    for i,j in q:
     if j<=cmax:times.append((i,j,side,k))
  if len(set(map(len,counts)))>1:clocks.append((side,[len(z)for z in counts]))
 return dict(clocks=clocks,times=times)
def scan(A,job,w=None,n=3350):
 q=A.point(job)
 y=A.run(q,n,w)
 info=initial_score(y,9)
 pairs=[]
 for col in [45,46,47,18]:
  k=int(y[:,col].argmin())
  pairs.append([k,float(y[k,col])*1000])
 t=int(slip(y).argmax())
 return dict(job=job,pairs=pairs,clock=info,peak=slip(y)[t],time=t,category=phase(q.s,t),id=y[t,0],installed=int(y[:,120].argmax()),firstTouch=y[:12,[45,46]].min(0)*1000)
def run():
 A=Lab(9)
 for a in ['Main','Walk','Legacy']:
  jobs=jobs4(TRAIN,[a])
  rows=A.map(lambda j:scan(A,j),jobs)
  print(a,'clock',sum(bool(q['clock']['clocks'])for q in rows),'overload',sum(q['peak']>=.25 for q in rows),'start gaps',sum(min(r[1]for r in q['pairs'])<0 for q in rows),flush=True)
  dump('fit/prefix'+a+'.json',rows)
 print(A.stats())
if __name__=='__main__':run()
