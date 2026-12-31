from pushtrain import *
def install(w,start,name,scale=1.,field='config'):
 a=np.array(read('fit/'+name+'.json')[field]);w[start:start+len(a)]=a*scale;return w
def rootpush(fac=1.,v=99):
 w=mix0()
 x=np.load('tmp/push_'+str(v)+'.npy')
 return pushparams(x*fac,w)
def contact(ks=(0,1),w=None):
 if w is None:w=rootpush(.80)
 if ks:w[13500]=1.
 for k in ks:install(w,13516+64*k,'grip'+str(k),field='weights')
 return w
def config(z,t):
 w=z.copy()
 for k,key in t.items():install(w,k,key)
 return w
def tempo_one(A,arg):
 j,w=arg;a=get(A,j,'run');p=marker(a,a.s)
 b=at(a.s,'race');e=end(a.s,'race')
 y=A.run(a,e-a.pos+900,w)
 s=slip(y);m=moments(y)
 if len(y)<e-a.pos:return [9,9,0,9,0,0,99,0,99]
 v=[y[k-a.pos-60:k-a.pos,5].mean()for t,k,u in p]
 lift=min(v[j]-v[j-2]for j in (2,6))
 err=max(abs(v[j]-p[j][2])for j in (2,6))
 q=y[b-a.pos:e-a.pos];rmse=np.mean((q[:,5]-q[:,50])**2)**.5
 ok=len(y)>=e-a.pos+900 and m[0]>=30 and m[1]>=30 and m[2]and not m[3]and m[5]<50 and y[:,18].min()>=0
 hit=bool(s.max()<.25 and ok and rmse<=.06 and err<=.04 and lift>=.055)
 return [s.max(),rmse,lift,err,int(ok),int(hit),m[0],y[:,120].max(),bw(q).max()]
def compare():
 A=Lab(14);B=jobs4([F,F2],['Tempo'])
 for fac in [0.,.54,.69,.77,.84,.92,1.,1.12]:
  w=rootpush(fac)
  z=A.map(lambda j:tempo_one(A,(j,w)),B)
  a,b,c,d,e,h,m,g,f=np.array(z).T
  print(fac,clean([sum(h),max(a),sum(a>=.25),b.mean(),min(c),sum(c<.055),sum(d>.04),sum(e),min(m),max(g),f.mean()]),round(time.time()-A.t0,2),flush=True)
  dump(f'fit/pushScale{round(100*fac)}.json',dict(x=z,cost=A.stats()))
if __name__=='__main__':compare()
