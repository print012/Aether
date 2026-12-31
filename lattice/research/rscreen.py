from lift4 import *
def moments(y):
 # Each complete physical swing and landing within this segment
 m=len(y)
 upper=hi(y);cl=[];ht=[];agreement=1;trips=0;short=0;drift=[]
 for i in (0,1):
  seg=[(a,b)for a,b in chunks(upper[:,i]<5)if b-a>=4]
  for k in [8,40]:
   if len(seg)!=sum(1 for a,b in chunks(y[:,i+k]<5)if b-a>=4):agreement=0
  for z,(a,b)in enumerate(seg):
   if a<=15 or b>=m-1:continue
   if b-a<25:short+=1
   cl.append(y[a:b,14+i].max());ht.append(y[a:b,16+i].max()-y[a-15,16+i])
   end=seg[z+1][0]if z+1<len(seg)else len(y)
   if end==len(y):continue
   if end-b<12:trips+=1
   drift.append(np.maximum(y[b:end,10+i],y[b:end,12+i]).sum()*5.)
 return [1e3*min(cl,default=0.),1e3*min(ht,default=0.),agreement,short,trips,max(drift,default=0.)]
def round4(a,t):
 return next((p for p in a.s['events']if p['start']*4<=t<p['end']*4),{})
def rating(q,y):
 n=len(y);e=event(q.s,'race')
 j=at(q.s,'race')-q.pos;k=end(q.s,'race')-q.pos
 r=y[max(0,j):k];s0=slip(y);peak=int(np.argmax(s0))
 y0=y[peak];shape=moments(y)
 sm=y0[64:]
 b=hi(y);ok=n>=k+800 and k>0
 turn=round4(q,q.pos+peak)
 t=part=turn.get('tag','early')
 quality={}
 if len(r):
  quality=dict(impact=bw(r).max(),pen=r[:,19].max()*1e3,knee=np.mean(np.ptp(r[:,20:22],axis=0))*180/np.pi,air=int((hi(r).max(1)<5).sum()),v=r[:,5].mean(),height=r[:,25].min(),yawError=(r[:,24]-r[:,119]).std(),loadavg=bw(r).mean(),rSlip=slip(r).max())
 p=slip(y)>1.
 first=int(np.argmax(p)if p.any()else peak)
 duration=first
 t0=np.flatnonzero(s0>=.25)
 f=t0[0] if len(t0)else peak
 clear=shape[0];lift=shape[1]
 valid=bool(ok and s0.max()<.25 and clear>=30 and lift>=30 and shape[2] and not shape[3] and not shape[4] and shape[5]<50 and y[:,18].min()>=0.)
 return dict(j=q.job,key=key(q.job),peak=s0[peak],trueClear=clear,trueLift=lift,partial=valid,firstOver=int(q.pos+f),firstSlot=int(y[f,0]),firstOverPhase=float(y[f,1]),kind=t,stamp=q.pos+peak,risk=min(1.,float(y0[10:14].max())),peakGroup=int(y0[0]),phase=y0[1],lag=first-j,firstGeom=int(y[first,33]),firstSwing=int(y[first,2]),peakGeom=int(y0[33]),peakOmega=y0[69],tall=y[:,25].min(),gap=y[:,18].min()*1e3,peakY=y0[36],peakZ=y0[35],allMax=bw(y).max(),roll=shape[5],clock=bool(shape[2]),trips=shape[3]+shape[4],control=y[:,120].max(),over=int((s0>=.25).sum()),finished=bool(ok),window=n,**quality)
def describe(v,show=False):
 def avg(key):return round(float(np.mean([r[key]for r in v if key in r])),4)
 cols=[len(v),sum(x['partial']for x in v),sum(x['peak']>=.25 for x in v),sum(x['peak']>=1. for x in v),sum(x['gap']<0 for x in v),sum(x['trueClear']<30 for x in v),sum(x['trueLift']<30 for x in v),sum(not x['clock']for x in v),sum(not x['finished']for x in v),avg('impact'),avg('knee'),avg('pen'),avg('peak')]
 if show:print('n quickPass slip scuff gap clear lift clock early impact knee pen peak',cols)
 return cols
def check(A,args):
 job,w,mem=args
 q=get(A,job,'run')
 y=A.run(q,end(q.s,'race')-q.pos+844,w,mem=mem)
 return rating(q,y)
def results(A,items,names,group,arms,log=True):
 jobs=jobs4([group],arms);out=[]
 for param,tag in zip(items,names):
  if isinstance(param,tuple):w,mem=param
  else:w=param;mem=None
  for a in arms:
   u=A.map(lambda j:check(A,(j,w,mem)),[j for j in jobs if j[0]==a])
   print(tag,a,group,describe(u),round(time.time()-A.t0,1),flush=True)
   if log:dump('fit/'+tag+'_'+group+'_'+a+'.json',u)
   out.extend(u)
 return out
def early():
 A=Lab(9);arms=['Hard','Lane','Tempo','Surge','Dash','Main']
 for g in [F,F2]:
  results(A,[zeros()],['raw'],g,arms)
 for v in (.0015,.003,.005,.0075):
  w=gen(4,v)
  results(A,[w],['raise%d'%round(v*1e5)],F,arms[:4])
 print(A.stats())
if __name__=='__main__':early()
