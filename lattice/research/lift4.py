from observe import *
from points4 import *
def gen(z=4,scale=.001,lo=.3,hi=.54,limit=4,width=1.7,edge=.05,target=0.,ex=.0):
 w=zeros()
 w[:9]=[1.,lo,hi,limit,width,edge,target,ex,1.]
 w[z+10]=scale
 return w
def body(a,i,l=1,g=F):return (a,g,i,l)
def window(A,j):
 x=load4(j[0],j[2],j[3],j[1]);t=slip(x).argmax()
 b=np.where(slip(x)>.6)[0]
 if len(b):t=int(b[0])
 if j[0]in ['Main','Dash','Surge']:
  t=at(case(*j)[0],'race')+182
 t=t-max(i for i,k,z in [] )if False else t
 i0=max(i for i,b,k in steps(x)if i<t)
 n=max(0,i0-56)
 k='run' if n<end(case(*j)[0],'race')-220 else 'back'
 start=get(A,j,k)
 if n<start.pos:start=A.point(j)
 return A.jump(start,n),int(t-n)
def sweep():
 A=Lab(10)
 jobs=[body('Hard',12),body('Lane',11),body('Hard',15,-1),body('Hard',13),body('Tempo',1),body('Dash',1,-1)]
 items=A.map(lambda j:window(A,j),jobs)
 weights=[zeros()];tags=['base']
 for z in (4,6,3,0):
  for v in [-.0004,.0002,.0005,.001,.002,.004,.008,.012]:
   weights.append(gen(z,v));tags.append(f'{z} {v:.4f}')
 def calc(g):
  w,(a,t)=g
  y=A.run(a,260,w)
  if len(y)<150:return (99.,0,0,99.)
  side=int(y[t,2])
  z=y[70:87,14+side]
  return (slip(y[55:138]).max(),z.min()*1000,y[56:108,14+side].max()*1000,slip(y[138:]).max())
 u=np.array(A.map(calc,[(w,q)for w in weights for q in items])).reshape(len(weights),len(items),4)
 for tag,row in zip(tags,u):print('%-9s'%tag,'  '.join('%.3f %+.2f %.3f'%(a,b,d)for a,b,c,d in row))
 print(A.stats())
if __name__=='__main__':sweep()
