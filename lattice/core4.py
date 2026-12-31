"""Aether Reflex. Frozen Lattice kept in-place, never rebuilt for actuation."""
import os,sys,datetime,time,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
L=Path(r'E:\Aether_OneHour_20261231')
assert ROOT==Path(r'E:\Aether_L4_20261231')
sys.dont_write_bytecode=True
def env():
 for k in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','XDG_CACHE_HOME','MPLCONFIGDIR'):os.environ[k]=str(ROOT/'tmp')
 os.environ['CUDA_VISIBLE_DEVICES']='-1'
 for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
 os.environ['ZIG_GLOBAL_CACHE_DIR']=str(ROOT/'cache/global')
 os.environ['ZIG_LOCAL_CACHE_DIR']=str(ROOT/'cache/local')
env()
sys.path.insert(0,str(L))
os.chdir(L)
try:
 import evaluate as prev
 from base import *
 from engine import box,Policy,cf,threading,strict,MODEL_SHA,model_sha
 import export as deploy3,missions as ms,criteria
 from functools import lru_cache
 from collections import Counter,defaultdict
 import csv,subprocess
finally:
 os.chdir(ROOT)
 env()
sys.path.insert(0,str(ROOT))
D=ROOT
T0=datetime.datetime.fromisoformat('2026-12-31T06:27:28+00:00').timestamp()
END=T0+7200
def left():return END-time.time()
WEIGHT=L/'models/Lattice.npz'
L3INFO=read(L/'models/Lattice.json')
L3BIN=L/L3INFO['controller']
C3=L/'actorLattice.c'
H3=L/'frozen.json'
L3HASH='f68e0f0493781e3fe2ea2e82322eb9ce2985ec295f8e3d819cab67c101c9e5e9'
MANIFEST='d27a1ffd9bd2e3e91d64daef552dcc37f0dd83cb400fba01d8773f56ba618d0e'
def import_lock():
 assert __debug__ and sha(H3)==MANIFEST and sha(WEIGHT)==L3HASH
 assert sha(C3)==L3INFO['sourceSHA'] and sha(L3BIN)==L3INFO['dllSHA']
def verify3():
 import_lock()
 frozen=read(H3)
 for name,h in frozen['pins'].items():
  p=Path(name)
  if not p.is_absolute():p=L/p
  assert sha(p)==h,p
 return {str(k):sha(k)for k in [WEIGHT,L3BIN,C3,L/'models/Lattice.json',H3,L/'phase.json',L/'export.py',L/'engine.py',L/'evaluate.py',L/'missions.py',L/'host.c',prev.lib('host'),H/'strict.py',H/'trial.py',H/'independent.py',H/'audit.c',H/'metrics.py',H/'diagnose.py',H/'bodygaps.c',H/'measure.c',L/'criteria.py',L/'roots.json',H/'history_check/manifest.json',H/'paths.py']}
def frozen():
 import_lock()
 return deploy3.load('Lattice')
def csvwrite(path,rows):
 with open(path,'w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
F='ReflexFit';F2='ReflexAlt';F3='ReflexTurn';F4='ReflexWide'
V='ReflexDev';V2='ReflexCheck'
MEM='RecallTrain';MW='RecallDiverse';MV='RecallDev';MB='RecallNew'
B='ReflexBlind';B2='ReflexRepeat';OLD='HourBlind'
TRAIN=(F,F2,F3,F4);DEVS=(V,V2);EX=(MEM,MW,MV)
NEWARMS=['Main','Dash','Lane','Hard','Tempo','Walk','Surge']
ARMS=ms.ARMS
@lru_cache(None)
def groups4():
 x=read('roots4.json')
 for name in x:common.groups[name]=x[name]['seeds']
 return x
def case(a,g,i,l):
 assert 0<=i<16 and l in (-1,1)
 if a=='Clear':
  assert g=='Final'
  return ms.case('Clear','Final',i,l)
 if g==OLD:return ms.case(a,g,i,l)
 z=groups4()[g]
 if a in ('Surge','Span','Double'):s,c=paths.mission(a,g,i,l)
 elif a=='Legacy':s,c=ms.oldmake('field',g,i,l)
 else:s,c=criteria.make_task(a,g,i,l)[:2]
 k=g+f'{i:03d}'
 s=dict(s,group=g,root=k,uid=f'{a}_{k}_'+('L'if l>0 else 'R'))
 assert ahash(c)==s['intentSHA'] and c.dtype==np.float64
 return s,c,z['seeds'][k],z['q0'][k]
def key(job):
 a,g,i,l=job[:4];return f'{g}_{a}_{i:02d}_'+('L'if l>0 else 'R')
def jobs4(groups,arms=NEWARMS,n=16):
 return [(a,g,i,l)for g in groups for a in arms for i in range(n)for l in (1,-1)]
def formal():
 return jobs4([B,B2,OLD])+jobs4(['Final'],['Clear'])
def plan4():
 out=[]
 for job in formal():
  s,c,seed,h=case(*job)
  out.append(dict(job=list(job),uid=s['uid'],state=h,request=ahash(c),length=4*len(c),seed=str(seed)))
 return out
def make_roots():
 used=set()
 for p in [H/'docs/public_reset_sha.json',Path('E:/Aether_Archive/Night01_20261230/docs/public_reset_sha.json'),common.OLD/'docs/final_fingerprints.json']:
  for v in read(p).values():used.update(v.values())
 for f in ['docs/clean.json','docs/added.json']:
  for v in read(H/f)['hashes'].values():used.update(v.values())
 for f in ['origin/plan.json','frequency/reg.json','replication/reg.json','stride/plan.json','models/Scull/PostureFit.json','models/Scull/PostureCheck.json','history_check/manifest.json']:
  used.update(read(H/f)['q0'].values())
 used.update(read(G/'eval/CompactTest_plan.json')['q0'].values())
 for fam,v in read(L/'roots.json').items():used.update(v['q0'].values())
 e=world();data={}
 for group in (*TRAIN,*DEVS,*EX,B,B2,MB):
  j=0;states={};seeds={};margin=[]
  while len(states)<16:
   a=[];seq=[]
   for i in range(j,j+512):
    seed=int.from_bytes(hashlib.sha256(f'Aether L4 20261231 zero margin {group} {i}'.encode()).digest()[:7],'little')
    g=np.random.default_rng(seed+77777);q=e.native.idle_qpos.copy()
    q[7:]+=g.uniform(-.015,.015,44);q[4]+=.5*g.uniform(-.01,.01);q[6]+=.5*g.uniform(-.01,.01);q[3:7]/=np.linalg.norm(q[3:7])
    a.append(q);seq.append(seed)
   x=np.array(a)
   gap=np.minimum(ms.gaps(x,e)[:,:9].min(1),ms.fullgap(x,e)[0])
   for q,v,seed in zip(a,gap,seq):
    j+=1
    if v<0:continue
    h=ahash(q);assert h not in used
    k=group+f'{len(states):03d}';e.reset(dict(seed=seed))
    assert np.array_equal(q,e.data.qpos)and not e.data.qvel.any()
    states[k]=h;seeds[k]=seed;used.add(h);margin.append(v*1000)
    if len(states)==16:break
  data[group]=dict(q0=states,seeds=seeds,gapMM=margin,examined=j)
  print(group,j,flush=True)
 dump('roots4.json',data)
def lock():
 assert not (D/'lattice.lock.json').exists()
 z=verify3()
 dump('lattice.lock.json',dict(utc=time.time(),start=T0,end=END,pins=z,oldManifest=MANIFEST,model=MODEL_SHA,weights=L3HASH,source=sha(C3),dll=sha(L3BIN)))
if __name__=='__main__':
 if 'lock'in sys.argv:lock()
 if 'plan'in sys.argv:
  if not (D/'roots4.json').exists():make_roots()
  a=plan4();assert len(a)==704
  dump('cases4.json',dict(utc=time.time(),inputs=a))
  print('inputs',len(a),sha('cases4.json'))
 if 'check'in sys.argv:
  x=frozen();e,b,d=x.get();m=e.model
  print('time',left(),sha(WEIGHT),mj.__version__)
  for i in range(44):
   print(i,m.joint(i+1).name,round(b[0,i],4),m.jnt_axis[i+1],m.actuator_gainprm[i,0],m.actuator_biasprm[i,2])
  for i in range(5,34):
   print(i,m.geom(i).name,m.geom_bodyid[i],m.geom_pos[i],m.geom_size[i])
