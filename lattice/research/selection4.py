from safety4 import *
def select4(harden=True,protect=True,dyn=79,thrust=False,phrase=True,softgain=.42,fore=.72):
 w=chooser(dyn,1.,softgain,fore)
 if not phrase:w[2048:13312]=0
 if harden:install(w,13516,'hardened',field='weights')
 if thrust:install(w,25000,'thrust')
 if protect:
  install(w,EDGE+16+512*4,'yaw47')
  install(w,EDGE+16+512*3,'yaw46')
 return w
def brief(o):
 return [sum(q['partial']for q in o),sum(q['peak']>=1. for q in o),sum(q['gap']<0 for q in o),sum(not q['finished']for q in o)]
def variants():
 A=Lab(10)
 cols=[('reset',select4(False,False,phrase=False)),('base',select4(True,False)),('withYaw',select4()),('noForce',level4(edge=None,sm=.42)),('enh',select4(thrust=True))]
 for g in [V,V2]:
  for arm in ('Hard','Lane','Tempo','Surge','Dash'):
   jobs=jobs4([g],[arm]);cum=[]
   buf=[]
   for tag,w in cols:
    if arm in ('Surge','Dash','Tempo')and tag not in ['withYaw','enh']:continue
    vals=A.map(lambda a:mini(A,w,a),jobs)
    cum.append((tag,*brief(vals)))
    buf.append([tag,vals])
   dump('fit/choice_'+g+arm+'.json',buf)
   print(g,arm,cum,round(time.time()-A.t0,1),flush=True)
 print(A.stats())
if __name__=='__main__':
 if 'select'in sys.argv:variants()
 if 'assemble'in sys.argv:
  save_net('Crane',select4())
  devtest(['Crane'],['Main','Walk','Tempo','Hard','Lane','Legacy','Dash','Surge'],V,11)
