from pathlib import Path
import sys,os,time,json,hashlib,datetime,ctypes as ct
D=Path(__file__).resolve().parent
H=Path(r'E:\Aether_Night02_20261230')
G=Path(r'E:\Aether_CompactL3_20261231')
ZIG=Path(r'D:\HAST-SEC-Five-Layer\AetherWalk_20261230_164645\deps\ziglang\zig.exe')
for k in ('TEMP','TMP','TORCH_HOME','CUDA_CACHE_PATH','XDG_CACHE_HOME'):os.environ[k]=str(D/'tmp')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path[:0]=[str(H),str(G/'src'),str(ZIG.parents[1])]
import common
import build,deploy,trial,strict,paths,oldfield,proof
import numpy as np,mujoco as mj
sys.path.insert(0,str(D))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def dump(p,data):
 p=Path(p);tmp=p.with_suffix('.partial')
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist')else str(x),allow_nan=False),encoding='utf8');os.replace(tmp,p)
T0=datetime.datetime.fromisoformat('2026-12-31T05:05:03+00:00').timestamp()
END=T0+3600
def left():return END-time.time()
def ptr(x):return ct.c_void_p(x._address if hasattr(x,'_address')else x.ctypes.data)
def world():return common.world()
WP=H/'models/Harbor.npz'
CP=G/'models/CompactL3.npz'
HP=read(H/'harbor.json')
HD=H/HP['library']
UNIT=143*44
ART=31150017
EXTRA=5*64*8*44+176
TAIL=3200+64*8*44+3*32*44+960+EXTRA
BASE=ART-151*32*UNIT-TAIL
NV=BASE+80*32*UNIT
POST=NV+3200+64*8*44+71*32*UNIT
def matrices(w):
 return np.vstack((w[BASE:NV].reshape(-1,143,44),w[NV+3200+64*8*44:POST].reshape(-1,143,44)))
def harbor():
 with np.load(WP)as d:return d['w'],d['P']
if __name__=='__main__':
 w,p=harbor();s=matrices(w)
 print('left',left(),BASE,POST,TAIL,s.shape, 'nonzero', np.sum(s!=0))
 print('dims', [ct.CDLL(str(HD)).msize(i)for i in range(10)])
 print('P',[(i,round(float(p[64+i]),2))for i in range(80)if p[64+i]!=0],p[270:310])
 print('rows',np.sum(abs(s).max((1,2))>0),np.sum(abs(s).max((0,2))>0),np.sum(abs(s).max((0,1))>0))
 print('nnz',np.count_nonzero(w[:BASE]),np.count_nonzero(w[-TAIL:]))
 for j in [1,5,10,14,20,29,33,43,48,61,65,71,75,80,92,106]:
  b=s[j*32:(j+1)*32]
  u=np.linalg.svd(b,compute_uv=False)
  print(j,'eff',np.round(np.percentile((u>1e-6).sum(1),[0,50,100]),1),'rank',np.round(u.mean(0)[::5],4),'max',abs(b).max())
