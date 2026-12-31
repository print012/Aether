from griptrain import *
from candidate import v2
def many(A,j,base):
 d=samples_ach(j);b=A.point(j[:4],d)
 t=at(b.s,'midIn')
 q=A.jump(b,t-5,base)
 y=A.run(q,582,base)
 r=(np.abs(y[:,3]-.728)<.001)&(np.abs(y[:,4]-.794)<.001)
 if not r.any():return
 peak=slip(y)
 a=int(np.flatnonzero(r)[0]);k=int(np.argmax(peak*r))
 b2,rec=store_point(A,q,q.pos+a,base)
 score=float(peak[k])
 # Retain difficult support windows only, plus deterministic well-behaved controls.
 keyfile=None
 if score>.218 or j[-1]%15==2 and j[2]<5:
  keyfile=f'gain{j[0]}_{j[2]}_{j[3]}_{j[4]}.npz'
  np.savez(dir4/keyfile,**dict(zip('squpvt',rec)))
 return dict(job=j,peak=score,id=k-a,phase=y[k,1],geom=y[k,33],v=y[k,35],file=keyfile)
def collect(count=68):
 A=Lab(10);base=v2(sm=False)
 jobs=[('Walk' if k%3==0 else 'Main',TRAIN[(i+k)%4],i,l,k)for k in range(12,12+count)for i in range(16)for l in (1,-1)]
 rows=[]
 for i,x in enumerate(A.pool.map(lambda j:many(A,j,base),jobs,buffersize=24)):
  if x is not None:rows.append(x)
  if not (i+1)%256:
   print(i+1,len(jobs),len(rows),sum(t['peak']>=.25 for t in rows),A.stats(),flush=True)
 dump('fit/support.json',dict(rows=rows,cost=A.stats()))
 print(len(rows),sum(t['peak']>=.25 for t in rows),sum(bool(t['file']) for t in rows),A.stats())
def loadJob(A,item):
 j=item['job'];d=samples_ach(j)
 with np.load(dir4/item['file'])as f:
  return restore_point(A,j[:4],[f[k]for k in 'squpvt'],d)
if __name__=='__main__' and 'collect' in sys.argv:collect()
