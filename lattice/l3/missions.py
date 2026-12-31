from base import *
from criteria import make_task
from clearance import gaps
from bodygaps import fullgap
from oldfield import make as oldmake
from paths import mission
for k in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','XDG_CACHE_HOME'):os.environ[k]=str(D/'tmp')
sys.path.insert(0,str(D))
ARMS=['Main','Dash','Lane','Hard','Tempo','Clear','Walk','Surge']
F='HourFit';V='HourDev';B='HourBlind'
def case(arm,group,i,leg):
 if arm=='Clear':
  s,c=oldmake('field','Final',i,leg)
  m=read(H/'history_check/manifest.json');common.groups['Final']=m['roots']
  k=s['root'];return s,c,m['roots'][k],m['q0'][k]
 if arm in ('Surge','Span','Double'):s,c=mission(arm,group,i,leg)
 else:s,c=make_task(arm,group,i,leg)[:2]
 k=group+f'{i:03d}'
 s=dict(s,group=group,root=k,uid=f'{arm}_{k}_'+('L'if leg>0 else 'R'))
 z=read(D/'roots.json')[group]
 common.groups[group]=z['seeds']
 assert ahash(c)==s['intentSHA']
 return s,c,z['seeds'][k],z['q0'][k]
def roots():
 used=set()
 for p in [H/'docs/public_reset_sha.json',Path('E:/Aether_Archive/Night01_20261230/docs/public_reset_sha.json'),common.OLD/'docs/final_fingerprints.json']:
  for v in read(p).values():used.update(v.values())
 for f in ['docs/clean.json','docs/added.json']:
  for v in read(H/f)['hashes'].values():used.update(v.values())
 for f in ['origin/plan.json','frequency/reg.json','replication/reg.json','stride/plan.json','models/Scull/PostureFit.json','models/Scull/PostureCheck.json']:
  used.update(read(H/f)['q0'].values())
 used.update(read(G/'eval/CompactTest_plan.json')['q0'].values())
 data={};e=world()
 for grp,n in [(F,48),(V,16),(B,16)]:
  seeds={};poses={};dist=[];j=0
  while len(seeds)<n:
   a=[];seq=[]
   for t in range(j,j+384):
    seed=int.from_bytes(hashlib.sha256(f'Aether CPU comparison 20261231 {grp} {t}'.encode()).digest()[:7],'little')
    g=np.random.default_rng(seed+77777);q=e.native.idle_qpos.copy();q[7:]+=g.uniform(-.015,.015,44);q[4]+=.5*g.uniform(-.01,.01);q[6]+=.5*g.uniform(-.01,.01);q[3:7]/=np.linalg.norm(q[3:7])
    a.append(q);seq.append(seed)
   z=np.stack(a);delta=np.minimum(gaps(z,e)[:,:9].min(1),fullgap(z,e)[0])
   for q,v,seed in zip(a,delta,seq):
    j+=1
    if v<0:continue
    e.reset(dict(seed=seed));assert np.array_equal(q,e.data.qpos)and not e.data.qvel.any()
    k=grp+f'{len(seeds):03d}';h=ahash(q);assert h not in used;used.add(h)
    seeds[k]=seed;poses[k]=h;dist.append(v*1e3)
    if len(seeds)==n:break
  data[grp]=dict(seeds=seeds,q0=poses,gapMM=dist,examined=j);print(grp,j,min(dist))
 return data
def tasks():
 return [(arm,i,leg)for arm in ARMS for i in range(16)for leg in (1,-1)]
def plan():
 z=[]
 for arm,i,leg in tasks():
  s,c,seed,h=case(arm,B,i,leg)
  z.append(dict(key=[arm,i,leg],uid=s['uid'],command=ahash(c),frames=4*len(c),q0=h,seed=seed))
 return z
if __name__=='__main__':
 assert not Path('roots.json').exists()
 dump('roots.json',roots());dump('blind_inputs.json',dict(inputs=plan(),utc=time.time(),arms=ARMS))
