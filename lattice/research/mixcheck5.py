from experience5 import *
def run(tag):
 with np.load('tmp/xb_'+tag+'.npz')as z:X,U=z['X'],z['U']
 models={k:memory_fit(X,U,k,'inverse',reg=.003)[0]for k in ['product','combined','geo']}
 models['scramble']=memory_fit(X,U,'product','inverse','scramble',.003)[0]
 for kind in ('Relay','Cascade'):
  z=evaluation5(tag,MV,kind,models,True,10,n=8);dump('fit/combination_'+kind+'.json',z)
if __name__=='__main__':run(sys.argv[1])
