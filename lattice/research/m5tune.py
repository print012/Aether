from experience5 import *
def tune(tag):
 with np.load('tmp/xb_'+tag+'.npz')as z:X,U=z['X'],z['U']
 # tune only using the RecallDev family, prior to sealing the model
 m={}
 for f in ('geo','product','combined','squared'):
  for r in [.00006,.0003,.001,.003,.01,.032,.11]:
   m[f+'_'+str(r)]=memory_fit(X,U,f,'inverse',reg=r)[0]
 for ang in [1.,.96,.91,.865,.82,.775,.73,.67]:
  m['geoOnly_'+str(ang)]=dict(mode='geometry',scale=ang)
 z=evaluation5(tag,MV,'Relay',m,False,10,n=12)
 dump('fit/tuning5.json',z)
if __name__=='__main__':tune(sys.argv[1])
