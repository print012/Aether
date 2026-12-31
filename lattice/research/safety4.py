from shockfit import *
def chooser(epoch=79,ratio=1.,sm=.42,fore=.72,prior=None):
 w=restorew(sm,.88,fore)
 if prior is not None:w=prior.copy()
 if epoch is not None:
  z=np.load('tmp/pressure'+str(epoch)+'.npy')
  w[REC+16:REC+1168]+=z[:1152]*.001*ratio
  w[EDGE+32:EDGE+512]+=z[1152:]*.00032*ratio
 return w
def test(A,w,ncase=24):
 zall=[]
 levels=[0.,8.,15.,24.,28.,35.,55.]
 for akey in [0,90]:
  source=mid(A,('Main',V,4,1),w)
  n=747;cases=[(source,15+(17*i)%104)for i in range(ncase//2)]
  out=map_shocks(A,cases,[w],levels,[akey,akey+180],n)[0]
  zall.append(out)
 return zall
def scan():
 A=Lab(10);report=[]
 for key in [(None,1.,.42,.72),(None,1.,0.,.72),(79,1.,.42,.72),(111,1.,.42,.72),(79,1.,0.,.72),(79,.8,.42,.72),(79,1.,.25,1.1),(99,1.,.42,.72)]:
  z=test(A,chooser(*key))
  f=lambda v:[int(report_shock(q,747)[3]) for q in v]
  row=dict(key=key,lat=f(z[0]),fore=f(z[1]),safety=[sum(r[0]==747 for r in v.reshape(-1,11))for v in z],data=z)
  print(key,row['lat'],row['fore'],row['safety'],round(time.time()-A.t0,2),flush=True)
  report.append(row)
 dump('fit/grid2.json',dict(results=report,cost=A.stats()))
if __name__=='__main__':scan()
