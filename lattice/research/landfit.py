from rscreen import *
def heel(v=None,all=False):
 w=zeros();k=1152;w[k:k+8]=[1.,1.99,2.023,0. if all else 1.,.176,.45,.045,21]
 if v is not None:w[k+16:k+16+len(v)]=v
 return w
def triggered(A,j):
 a=get(A,j,'run');y=A.run(a,end(a.s,'race')-a.pos,heel())
 sel=np.flatnonzero(y[:,145]>.1)
 if not len(sel):return
 first=sel[0];q=int(first-round(y[first,1]*52))
 return A.jump(a,a.pos+q,heel()),slip(y[q:q+130]).max()
def calc(A,t):
 b,w=t;z=A.run(b,152,w)
 if len(z)<152:return [10.,10.,1.,10.,-4.,0.,0.,0.,0.]
 he=min(z[:52,14+int(z[0,2])].max(),z[52:104,14+int(z[52,2])].max())
 return [slip(z).max(),bw(z).max(),z[:,120].max(),z[:,19].max()*1000,z[:,18].min()*1000,he*1000,np.mean(z[:52,5]),np.maximum(slip(z)-.219,0).sum(),z[19:28,14+int(z[0,2])].min()*1e3]
def cost(arr):
 s,p,h,pen,g,c,v,total,toe=np.moveaxis(arr,-1,0)
 pos=lambda x:np.maximum(x,0.)
 return pos(s-.222)*260+.8*pos(p-2.54)+.34*pos(pen-10.)+pos(4-g)*3+pos(30.45-c)*3+pos(1.997-v)*40+total*24+pos(.14-toe)*3+80*pos(h-.005)
def train():
 A=Lab(7);t=time.time();rng=np.random.default_rng(4512)
 B=[v for v in A.map(lambda j:triggered(A,j),jobs4([F,F2],['Tempo'])) if v]
 print('B',len(B),np.round([v for q,v in B],3),flush=True)
 idx=np.argsort([t[1] for t in B]);sel=np.unique(idx[np.linspace(0,len(B)-1,8).astype(int)])
 S=[B[i][0]for i in sel];B=[x[0]for x in B]
 def batch(xs,bank=S):
  out=np.array(A.map(lambda t:calc(A,t),[(b,heel(z))for z in xs for b in bank])).reshape(len(xs),len(bank),-1)
  loss=cost(out)
  return loss.mean(1)+.6*loss.max(1)+.1*np.mean((xs/.001)**2,1),out
 x=np.zeros(77);best,prev=batch(x[None]);win=x.copy();best=best[0];v=x.copy();initial=batch(x[None],B)[1][0]
 print('base',np.round(initial.max(0),5))
 for j in range(41):
  d=rng.normal(size=(8,77))*.00058*(.025**(j/40));d[:,:42]*=1.4;d[0]=v*.85
  pop=np.vstack([x,x+d,x-d,win]);f,z=batch(pop);i=f.argsort()
  if f[i[0]]<best:
   best=f[i[0]];win=pop[i[0]].copy()
  a=.65*pop[i[0]]+.35*pop[i[:4]].mean(0);v=.6*v+a-x;x=a
  if j%5==0:
   val=batch(win[None],B)[1][0];print(j,round(best,5),np.round(val.max(0),5),val[:,4:6].min(0),round(time.time()-t,1),flush=True)
   dump('fit/heelRun.json',dict(stats=A.stats(),weights=heel(win)[1152:1280],dev=val,before=initial,epoch=j))
if __name__=='__main__':train()
