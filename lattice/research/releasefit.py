from prefix import *
def rel(z=4,v=.002,pre=.043,post=.205,h=2.,p=.4,edge=.037):
 w=zeros();w[1024:1031]=[1.,pre,post,edge,h,max(1.,h),p]
 w[1034+z]=v
 return w
def phaseorg(A,j):
 q=A.point(j);s=q.s;t=at(s,'launch')
 return A.jump(q,t+84)
def scored(A,arg):
 q,w=arg;y=A.run(q,494,w)
 info=initial_score(y)
 L=hi(y)
 cycles=[]
 for i in [0,1]:
  for k in [8,40,0]:
   arr=y[:,k+i]if k else L[:,i]
   for a,b in chunks(arr<5):
    if 26<a and b<len(y)-16 and b-a>=2 and b-a<45:cycles.append(b-a)
 short=max(cycles,default=0)
 errs=int(short>=4)
 return [slip(y).max(),errs,int(bool(info['clocks'])),int(short),y[:,18].min(),y[:,120].max()]
def scan_release():
 A=Lab(12);items=jobs4(TRAIN,['Main','Walk'])
 # Shortlist all genuine off-clock incidents and nominal controls.
 weak={tuple(x['job'])for a in ['Main','Walk'] for x in read('fit/prefix'+a+'.json')if x['clock']['times']}
 items=[j for i,j in enumerate(items)if j in weak or i%7==2]
 B=A.map(lambda j:phaseorg(A,j),items)
 ws=[zeros()]+[rel(z,v) for z in [4,0,3,6]for v in [-.002,-.0005,.0005,.001,.002,.004,.008]]
 vals=np.array(A.map(lambda t:scored(A,t),[(q,w)for w in ws for q in B])).reshape(len(ws),len(B),-1)
 for w,z in zip(ws,vals):
  s,h,k,short,g,d=z.T
  print(w[1034:1041].argmax()if not w[1034:1041].min()else w[1034:1041].argmin(),w[1034:1041].sum(),np.round([s.max(),sum(s>=.25),sum(h),sum(k),np.sum(short),max(short),g.min(),d.max()],5),flush=True)
 dump('fit/releasegrid.json',dict(stats=A.stats(),score=vals))
if __name__=='__main__':scan_release()
