from basis import *
from prune import prune
def getz(name):return dict(np.load(D/'tmp'/(name+'_basis.npz')))
def combine(a,b,ids,t=1):
 for i in ids:
  if i in IDS:
   s=where(i)
   for k in ('Q','Y'):a[k][s]=(1.-t)*a[k][s]+t*b[k][s]
 return a
def version(ver=0,rank=128):
 a=getz(f'physics-{rank}-1e-5-1');a['aux']=prune(a['aux'])
 b=getz(f'focus{rank}_1e-5_0')
 assert np.array_equal(a['B'],b['B'])
 opts=[[],[0,78],[0,78,32,31,30],[0,78,*range(17,33)],[*range(17,33)],[48],[0,78,48],[0,78,48,*range(17,33)],[0,78,*range(17,33),48,75,77,74],[0,78,*range(17,33),11,12,13,14,15,16]]
 return combine(a,b,opts[ver])
if __name__=='__main__':
 for v in list(map(int,sys.argv[1:])):
  tag=f'Blend{v}';z=version(v);A=dense(*expand(z))
  jobs=[(s,i,l)for i,l in [(0,1),(0,-1),(3,-1),(5,1),(6,1),(6,-1)]for s in ['Main','Dash','Surge','Lane']]
  deep(A,jobs,tag,threads=13)
