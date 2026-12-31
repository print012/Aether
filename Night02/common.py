import os,sys,pathlib,hashlib,json,time,datetime
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
D=pathlib.Path(__file__).resolve().parent
R=pathlib.Path(r'D:\HAST-SEC-Five-Layer')
OLD=R/'AetherWalk_20261230_164645'
V10=R/'gemini-aether-l3-imitation-v10'
sys.path[:0]=[str(OLD/'deps'),str(V10)]
import numpy as np,mujoco as mj
from light_native import TaskConditionedEnv
import env_general_l3 as gen
sys.path.insert(0,str(D))
FAMS=D/'docs/newseeds.json'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
groups=json.loads(FAMS.read_bytes()) if FAMS.exists() else {}
START=datetime.datetime.fromisoformat("2026-12-30T18:38:45+00:00").timestamp()
END=START+14400
import threading
_world_lock=threading.RLock()
def world(extended=True):
    with _world_lock:return _make_world(extended)
def _make_world(extended=True):
    # V8 runway: move the front wall alone; never allow contact with any wall
    old=gen._arena_xml
    def extended_arena(raw):
        xml=old(raw)
        k='name="air_wall_2" type="box" pos="0 1.1 2.05"'
        assert xml.count(k)==1
        return xml.replace(k,k.replace('2.05','60.05'))
    if extended:gen._arena_xml=extended_arena
    try:e=TaskConditionedEnv()
    finally:gen._arena_xml=old
    m=e.model
    assert m.nu==44 and m.nq==51 and m.nv==50 and m.opt.timestep==.005 and m.geom_friction[0,0]==.5
    assert np.all(m.actuator_trnid[:,0]==np.arange(1,45))
    assert [m.body(x).name for x in [1,3,9,13,16,17,20,21]]==['pelvis','thorax','hand_l','hand_r','foot_l','toes_l','foot_r','toes_r']
    assert m.geom(0).name=='floor' and all(m.geom(i).name.startswith('air_wall_') for i in range(1,5))
    assert m.opt.cone==1
    return e
def dump(path,x):
    def convert(a):
        if isinstance(a,np.ndarray):return a.tolist()
        if isinstance(a,np.generic):return a.item()
        if isinstance(a,pathlib.Path):return str(a)
        raise TypeError(type(a))
    pathlib.Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=convert,allow_nan=False),encoding='utf-8')
def states(e,group):
    for k,v in groups[group].items():
        e.reset(dict(seed=v))
        yield k,e.data.qpos.copy()
def exact_control(e,old,want):
    idle=e.native.idle_ctrl
    target=np.clip(old+np.clip(want-old,-.05,.05),np.maximum(e.lo,old-.05),np.minimum(e.hi,old+.05))
    a=np.clip((target-idle)/.6,-1.,1.).astype(np.float32)
    y=np.clip(idle+.6*a.astype(np.float64),np.maximum(e.lo,old-.1),np.minimum(e.hi,old+.1))
    return np.clip(idle+.6*((y-idle)/.6).astype(np.float32).astype(np.float64),e.native.ctrl_low,e.native.ctrl_high)
def pressure():
    import psutil
    mb=psutil.virtual_memory().available/2**20
    if mb<3000:return 'ram'
    try:
        with open(D/'logs/resources.jsonl','rb') as f:
            f.seek(max(0,os.path.getsize(f.name)-8192))
            last=[json.loads(t) for t in f.readlines()[-4:]]
        if time.time()-last[-1]['utc']<25:
            if last[-1].get('freeCommitGB',10)<3:return 'commit'
            if all(r.get('pages_in_sec',0)>2200 for r in last):
                # Includes ordinary file-backed reads. Check pressure against output/commit and swap deltas.
                if (mb<8192 or last[-1].get('freeCommitGB',20)<8 or
                    sum(r.get('pages_written_sec',0) for r in last)>240 or
                    last[-1].get('pageFileGB',0)-last[0].get('pageFileGB',0)>.08):return 'paging'
            if last[-1].get('freeMiB',5000)<1200:return 'vram'
    except Exception:pass
    return None

def reset_fingerprint(group,root):
    if group in ('Span','RangeWind'):
        return json.loads((D/'docs/added.json').read_bytes())['hashes'][group][root]
    if group in ('Clean','Spots','Balance'):
        return json.loads((D/'docs/clean.json').read_bytes())['hashes'][group][root]
    return json.loads((D/'docs/public_reset_sha.json').read_bytes())[group][root]
if (D/'docs/clean.json').exists():
    groups.update(json.loads((D/'docs/clean.json').read_bytes())['groups'])

if (D/'docs/added.json').exists():groups.update(json.loads((D/'docs/added.json').read_bytes())['groups'])
