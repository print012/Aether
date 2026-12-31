from live4 import *
from releasefit import rel
from lift4 import gen
def mix0():
 w=gen(4,.00175)
 w[128:940]=read('fit/brake.json')['weight']
 w+=rel(4,.0075)
 w[1152:1280]=read('fit/heelRun.json')['weights']
 return w
def one(j):
 assert j[1] in TRAIN+DEVS
 return record(j)[0]
def desc(rows):
 return dict(n=len(rows),strict=sum(x['passed']for x in rows),zero=sum(x['fromReset']for x in rows),mixed=sum(x['mixed']for x in rows),legacy=sum(x['legacy']for x in rows),complete=sum(x['completed']for x in rows),over=sum(x['slip']>=.25 for x in rows),changed=sum(x['changedSteps']>0 for x in rows),causes=Counter(t for x in rows if x['why']for t in x['why'].split('|')),maxSlip=max(x['slip']for x in rows),minGap=min(x['gapMM']if x['gapMM']is not None else 0 for x in rows))
def devtest(tags,arms,group=V,workers=12,n=16):
 t=time.time();steps=0
 assert group in TRAIN+DEVS
 with cf.ProcessPoolExecutor(workers)as pool:
  for a in arms:
   jobs=[(*j,name)for name in tags for j in jobs4([group],[a],n)]
   vals=list(pool.map(one,jobs,buffersize=workers*3))
   for tag in tags:
    x=[z for z in vals if z['model']==tag];s=desc(x)
    steps+=sum(u['steps']for u in x)
    print(tag,group,a,*(s[k] for k in ['strict','mixed','legacy','over','changed']),s['causes'],round(time.time()-t,1),steps,flush=True)
    dump('fit/dev_'+tag+'_'+group+'_'+a+'.json',dict(info=s,rows=x))
 print('DEV',steps,round(time.time()-t,1))
if __name__=='__main__':
 if 'first'in sys.argv:
  save_net('Sprout',mix0())
  devtest(['L3','Sprout'],['Main','Tempo','Legacy','Walk','Hard','Lane','Surge','Dash'],V,14)
 else:devtest(sys.argv[1].split(','),sys.argv[2].split(','),sys.argv[3],int(sys.argv[4]))
