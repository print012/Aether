from impulse import *
def test(threads):
 A=Lab(threads)
 for ix,wt in enumerate([zeros(),v2(sm=False),soft(v2(sm=False),'Main',164,.45),soft(v2(sm=False),'Main',164,.8),soft(v2(sm=False),'Main',164)]):
  wt[BAL]=1.
  a=mid(A,('Main',F,1,1),wt)
  levels=[0.,3.,8.,15.,30.,55.,85.]
  angles=[0,180,90,-90];n=780;cases=[(a,t)for t in range(35,139,13)]
  q=map_shocks(A,cases,[wt],levels,angles,n)[0]
  print(ix,'n, standing, recovered, strictProxy, slipOK, gapErr, lowClear, peak, latePeak, detector,lat',flush=True)
  for amp,u in zip(levels,q):
   print(ix,amp,report_shock(u[:2],n)[:9],report_shock(u[2:],n)[1:5],flush=True)
  dump(f'fit/pulse{ix}.json',dict(levels=levels,angles=angles,n=n,results=q,cost=A.stats()))
if __name__=='__main__':test(int(sys.argv[1]))
