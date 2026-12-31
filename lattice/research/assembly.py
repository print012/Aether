from cushionfit import *
from development import *
def soft(w,arm,epoch=None,scale=1.,start=.4,ramp=.016):
 b=['Main','Dash','Surge'].index(arm)
 if epoch is None:
  h=read('fit/soft'+arm+'.json')
  x=np.array(h['config'])[16:616].reshape(5,24,5)
  return configC(w,x*(1000*scale),b,start,ramp)
 return configC(w,np.load('tmp/soft'+arm+'_'+str(epoch)+'.npy')*scale,b,start,ramp)
def v1(h=.68,grip=(0,1),bend=True,compliant=True):
 w=contact(grip,rootpush(h))
 if bend:install(w,2048+1024,'turn47')
 if compliant:
  w=soft(w,'Main',127)
  w=soft(w,'Dash',127)
 return w
def assess():
 A=Lab(12)
 modes=[('light',v1(grip=(),bend=False),['Main','Dash','Surge','Tempo']),('friction',v1(),['Hard','Lane'])]
 for name,w,arms in modes:
  for g in (F2,V,V2):
   results(A,[w],[name],g,arms)
 print(A.stats())
def early(tag):
 w=v1(bend=False)
 save_net(tag,w)
 devtest([tag],['Main','Tempo','Walk','Legacy','Dash','Surge'],V,12)
if __name__=='__main__':
 if 'fast'in sys.argv:assess()
 if 'full'in sys.argv:early(sys.argv[2])
