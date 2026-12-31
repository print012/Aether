from edgeopt import *
def level4(curves=('wide47','wide46'),edge='edgeforce',sm=0.,gain=1.,push=.64,fric=(0,1)):
 w=v2(push,curves,fric,sm=False)
 if sm:w=soft(w,'Main',164,sm)
 if edge:
  w[BAL]=1.;w[REC:REC+5]=[1.,.148,.21,.982,.56]
  w[EDGE]=1.
  install(w,EDGE+16,edge)
  w[EDGE+32:EDGE+512]*=gain
 return w
def mini(A,w,job):
 q=get(A,job,'run');n=end(q.s,'race')-q.pos+855
 y=A.run(q,n,w)
 return rating(q,y)
def compareturn():
 A=Lab(10)
 for group in [F,F2,F3]:
  for tag,curve in [('unmod',()),('wide',('wide47','wide46')),('close',('arc47','wide46')),('plain',('turn47',))]:
   w=level4(curve,None)
   inputs=[(a,group,i,l)for a in ['Hard','Lane']for i in range(7,16) for l in (1,-1)]
   rows=A.map(lambda j:mini(A,w,j),inputs)
   dump(f'fit/look{tag}_{group}.json',rows)
   print(tag,group,[(k,sum(r['partial']for r in rows if r['j'][0]==k),sum(r['peak']>1. for r in rows if r['j'][0]==k))for k in ['Hard','Lane']],round(time.time()-A.t0,1),flush=True)
 print(A.stats())
def assess_shocks():
 A=Lab(9);out=[]
 specs=[(None,0.,1.),('edgeforce',0.,1.),('edgecalm',0.,1.),('edgeforce',.2,1.),('edgeforce',.55,1.),('edgeforce',1.,1.),('edgeforce',0.,.75),('edgeforce',0.,1.25)]
 for key,s,gain in specs:
  w=level4((),key,s,gain);a=mid(A,('Main',F2,3,-1),w)
  levels=[0.,4.,11.,17.,25.,35.,50.];angles=[0.,180.,90.,-90.]
  cases=[(a,t)for t in range(17,121,13)];n=721
  z=map_shocks(A,cases,[w],levels,angles,n)[0]
  print(key,s,gain,'strict lat/forward,recovery count,peak,late',[(int(k),int(report_shock(v[:2],n)[3]),int(report_shock(v[2:],n)[3]),int(report_shock(v,n)[2]),round(float(report_shock(v,n)[7]),3),round(float(report_shock(v,n)[8]),3))for k,v in zip(levels,z)],round(time.time()-A.t0,1),flush=True)
  out.append(dict(edge=key,soft=s,gain=gain,levels=levels,angles=angles,vals=z))
 dump('fit/shock_scales.json',dict(stats=A.stats(),experiments=out))
if __name__=='__main__':
 if 'turn'in sys.argv:compareturn()
 if 'shocks'in sys.argv:assess_shocks()
