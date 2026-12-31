from curvefit import *
from prefix import initial_score
def define(w,group,z=None,threshold=.147,cut=.39,loads=70.,slew=21.):
 out=w.copy();out[13500]=1.
 k=13516+64*group
 out[k:k+10]=[1.,threshold,slew,0.,loads,cut,0.,0.,0.,0.]
 if z is None:z=np.array([[-.004,0.,0.,.004,-.002,0.,0.],[0.,-.003,0.,0.,0.,.002,0.]])
 out[k+12:k+12+np.size(z)]=np.ravel(z)
 return out
def samples_ach(job):
 a,g,i,l,*extra=job
 s,c,q,h=case(a,g,i,l)
 if len(extra):
  alt='Afferent'+str(extra[0])
  if a=='Legacy':s,c=ms.oldmake('field',alt,i,l)
  else:s,c=paths.mission(a,alt,i,l)
  s=dict(s,group=g,root=g+f'{i:03d}',uid='explore_'+s['uid'])
 return s,c,q,h
def grab(A,arg):
 j,w,group=arg
 a,g,i,l,*extra=j
 if a=='Legacy':
  pt=A.point(j[:4],samples_ach(j))
  t0=at(pt.s,'cruise')-415
  n=890
 elif group==1:
  pt=get(A,j,'down')
  t0=pt.pos;n=2950
 else:
  pt=A.point(j[:4],samples_ach(j));t0=at(pt.s,'midIn')-55
  n=825
 if pt.pos<t0:pt=A.jump(pt,t0,w)
 y=A.run(pt,n,w)
 if group==1:ids=(y[:,68]<-.03)&(y[:,67]<.94)&(y[:,70]==0)&(y[:,67]>.495)
 elif group==0:ids=(y[:,68]>.035)&(y[:,67]<.95)&(y[:,70]==0)&(y[:,67]>.495)
 else:ids=(abs(y[:,68])<=.035)&(y[:,67]<.95)&(y[:,70]==0)&(y[:,67]>.495)
 if not ids.any():return None
 idx=int((slip(y)*ids).argmax());row=y[idx]
 k=int(max(idx-42,0))
 # start the short branch before the contact transition
 b,x=store_point(A,pt,t0+k,w)if k>0 else store_point(A,pt,t0+1,w)
 p=dir4/('fr'+str(group)+'_'+key(j)+'_'+str(extra[0]if extra else 'main')+'.npz')
 np.savez(p,**dict(zip('squpvt',x)),cmd=b.c[b.pos//4:b.pos//4+80])
 return dict(job=j,mode=group,name=p.name,t=idx+t0,phase=row[1],v0=row[3],v1=row[4],peak=slip(y)[idx],sz=row[35],leg=row[2],geom=row[33],k=idx-k)
def make_data(pool):
 A=Lab(pool);wt=mix0()
 for group in [0,1,2]:
  if group==0:
   inp=jobs4(TRAIN,['Main','Walk','Legacy'])+[(a,F3,i,l,e)for e in [1,2,3]for a in ['Main','Walk'] for i in range(16)for l in (1,-1)]
  elif group==1:inp=jobs4(TRAIN,['Walk'])
  else:inp=jobs4(TRAIN,['Legacy'])
  out=[v for v in A.map(lambda j:grab(A,(j,wt,group)),inp)if v]
  dump(f'fit/slipbank{group}.json',dict(cases=out,cost=A.stats()))
  print(group,len(out),sum(v['peak']>=.25 for v in out),[(v['job'][0],round(float(v['peak']),3),round(float(v['phase']),2),round(float(v['v0']),2),round(float(v['v1']),2),round(float(v['sz']),2),int(v['geom']))for v in sorted(out,key=lambda s:-s['peak'])[:10]],A.stats(),flush=True)
def load(A,o):
 j=o['job'];s,c,seed,h=samples_ach(j)
 with np.load(dir4/o['name'])as f:
  p=restore_point(A,j[:4],[f[i]for i in 'squpvt'],(s,c,seed,h));assert np.array_equal(f['cmd'],c[p.pos//4:p.pos//4+80])
 return p
def sim(A,p,w,n=144):
 y=A.run(p,n,w)
 if len(y)<n:return [10.,8.,-5.,4.,10.,30.,1.]
 k=slip(y)
 return [k.max(),np.maximum(k-.210,0.).sum(),y[:,18].min()*1e3,bw(y).max(),y[:,19].max()*1e3,y[:,120].max(),len(initial_score(y)['clocks'])]
def evaluate(A,ws,bank,n=144):
 z=np.array(A.map(lambda t:sim(A,*t,n),[(b,w)for w in ws for b in bank])).reshape(len(ws),len(bank),-1)
 sl,e,g,p,d,zr,f=np.moveaxis(z,-1,0)
 pos=lambda x:np.maximum(x,0.)
 l=150*pos(sl-.212)+250*pos(sl-.24)+45*e+.1*pos(p-1.87)+.1*pos(d-7.6)+.4*pos(6.-g)+10*zr+2*pos(sl-.18)+f*2.
 return l.mean(1)+.4*l.max(1),z
def status(x):
 a=x.T
 return clean([sum(a[0]>=.25),a[0].max(),a[0].mean(),a[2].min(),a[3].max(),a[4].max(),a[5].max(),sum(a[6])])
def train(kk,num,pool):
 A=Lab(pool);rng=np.random.default_rng(1910+kk)
 slots=read(f'fit/slipbank{kk}.json')['cases'];slots.sort(key=lambda q:-q['peak'])
 B=[load(A,x)for x in slots[:min(len(slots),76)]]
 S=B[:10]+B[12::13]
 x=np.zeros(45);x[0]=.142;x[1]=.42;x[2]=20.;base=mix0()
 def code(p):return define(base,kk,p[3:]*.0027,np.clip(p[0],.075,.18),np.clip(p[1],.21,.6),90.,np.clip(p[2],9.,45.))
 std=np.r_[.014,.035,3.0,np.full(42,.77)];v=x*0.
 def batch(xs,b=S):
  scores,z=evaluate(A,list(map(code,xs)),b)
  return scores+.025*np.mean(xs[:,3:]**2,axis=1),z
 f,z=batch(x[None]);best=f[0];record=z[0];win=x.copy()
 z0=batch(x[None],B)[1][0]
 print('init',kk,status(z0),flush=True)
 for j in range(num):
  d=rng.normal(size=(9,len(x)))*std*.065**(j/num)
  d[0]=v*.7
  cand=np.vstack([x,x+d,x-d,win]);scores,arr=batch(cand);order=scores.argsort();id=order[0]
  if scores[id]<best:best=scores[id];record=arr[id];win=cand[id].copy()
  new=.56*win+.44*np.mean(cand[order[:4]],axis=0)
  v=.64*v+new-x;x=new
  if j%10==0 or j==num-1:
   z=batch(win[None],B)[1][0]
   print(kk,j,round(float(best),4),round(time.time()-A.t0,2),status(z),flush=True)
   dump(f'fit/grip{kk}.json',dict(group=kk,step=j,cost=A.stats(),x=win,weights=code(win)[13516+64*kk:13580+64*kk],before=z0,after=z))
if __name__=='__main__':
 if sys.argv[1]=='data':make_data(int(sys.argv[2]))
 else:train(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
