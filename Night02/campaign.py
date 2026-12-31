"""Freeze all controllers, commands and denominators before any evaluation. Never select a model from a test trial."""
from proof import *
from paths import mission
import stress
import study
import itertools,subprocess
ROOT=D/'public'
# Same unconditioned roots and instructions in the model comparison within each group.
TABLE={
 'Motor':[('Main','Main'),('Wind','Main')],
 'Speed':[('Dash','Dash'),('Wind','Dash')],
 'Walk':[('Course','Walk'),('Fast','Delicate'),('Wind','Walk')],
 'Range':[('Sweep','Range')],
 'Span':[('Hold','Span')],
 'Clean':[('Main','Main'),('Top','Top')],
 'Open':[('Slalom','Curve')],
 'Extra':[('Surge','Surge')],
 'Robust':[('Double','Double')],
 'Balance':[(f'Load{p}',p) for p in [0,5,85,170]],
}
CORE=['common.py','build.py','mujoco.def','actorArrival.c','models/Wind.npz','release.json','tracks.py','trial.py','courses.py','deploy.py','fastdeploy.py','clearance.py','distance.c','bodygaps.py','bodygaps.c','judge.py','metrics.py','diagnose.py','measure.c','audit.c','certifypre.c','strict.py','stress.py','loadmeter.c','loadcheck.c','gustloop.py','arena.py','feet.py','stones.py','pulse_step.c','proof.py','markcheck.py','memoryfit.py','study.py','legacyaudit.py','oldfield.py','paths.py','interval_policy.py','campaign.py','docs/added.json','spanregister.py','docs/PROTOCOL.md','docs/GROWTH_PLAN.md','docs/TRANSFER_PLAN.md','docs/newseeds.json','docs/public_reset_sha.json','docs/clean.json','cleanregister.py']
def keys(group):
    return [(group,arm,kind,i,side)for i in range(len(groups[group]))for side in (1,-1)for arm,kind in TABLE[group]]
def folder(key):
    group,arm,kind,i,leg=key
    return ROOT/group/arm/(group+f'{i:03d}_'+('L'if leg>0 else 'R'))
def launchconfig(group):
    p=read(ROOT/'frozen.json');confirm(p['pins'])
    assert p['table']==json.loads(json.dumps(TABLE)) and p['body']==MODEL_SHA
    return p
def identify(key,p):
    group,arm,kind,i,side=key
    if group=='Balance':
        s,c,extra=stress.commands(group,i,side,kind)
    else:s,c=mission(kind,group,i,side)
    wp,actor=p['control']['Wind' if arm=='Wind' else 'Night02']
    return wp,actor,s,c
def freeze(actor,wp):
    assert not ROOT.exists()
    e=world();assert model_sha(e.model)==MODEL_SHA
    old=read(D/'release.json')['Wind']
    assert sha('actorArrival.c')==old['src'] and sha('models/Wind.npz')==old['sha']
    src=[*CORE,wp,actor+'.c','pulse'+actor+'.c','train'+actor+'.c','docs/FINAL_PLAN.md']
    dlls=[build(n) for n in (actor,'pulse'+actor,'train'+actor,'actorArrival','measure','audit','certifypre','distance','bodygaps','loadmeter','loadcheck')]
    env=[V10/'light_native.py',V10/'imitation_env_v4.py',R/'HAST-SEC/five_layer/phase6/env_general_l3.py',R/'HAST-SEC/ReflexBody/model/body_torque.xml',R/'HAST-SEC/ReflexBody/model/idle_stand.json',pathlib.Path(mj.__file__).parent/'mujoco.dll']
    result=dict(control=dict(Wind=['models/Wind.npz','actorArrival'],Night02=[wp,actor]),table=TABLE,pins=pinned(src),libraries=pinned(dlls),body=MODEL_SHA,system=dict(python=sys.executable,pythonVersion=sys.version,mujoco=mj.__version__,numpy=np.__version__),inputs={str(f):sha(f)for f in env},tasks={})
    for group in TABLE:
        items=[]
        for key in keys(group):
            _,_,s,c=identify(key,result)
            items.append(dict(key=key,frames=len(c)*4,command=ahash(c),q0=reset_fingerprint(group,s['root']),spec=hashlib.sha256(json.dumps(s,sort_keys=True,default=canon).encode()).hexdigest()))
        result['tasks'][group]=items
    result['num']=sum(map(len,result['tasks'].values()))
    result['utc']=time.time()
    ROOT.mkdir()
    dump(ROOT/'frozen.json',result)
    dump(ROOT/'seal.json',dict(at=time.time(),manifest=sha(ROOT/'frozen.json')))
    print('registered',result['num'],sha(ROOT/'frozen.json'))
def worker(args):
    task,action=args;key=tuple(task['key'])
    group,arm,kind,i,side=key
    loc=folder(key)
    p=read(ROOT/'frozen.json');wp,actor,s,c=identify(key,p)
    assert task['command']==ahash(c) and task['q0']==reset_fingerprint(group,s['root']) and task['frames']==4*len(c)
    assert task['spec']==hashlib.sha256(json.dumps(s,sort_keys=True,default=canon).encode()).hexdigest()
    if action=='run' and (loc/'verified.json').exists():action='hash'
    if group=='Balance':return stress.execute_case(loc,wp,actor,group,i,side,kind,action)
    if action=='run':return run(loc,wp,actor,s,c)
    return verify(loc,wp,actor,s,c,filesOnly=action=='hash')
def perform(group,action='run',jobs=9,subset=None):
    assert read(ROOT/'seal.json')['manifest']==sha(ROOT/'frozen.json')
    p=launchconfig(group);confirm(p['libraries'])
    for k,v in p['inputs'].items():assert sha(k)==v,k
    todo=p['tasks'][group];assert [list(k)for k in keys(group)]==[t['key']for t in todo]
    if subset is not None:todo=[t for t in todo if tuple(t['key']) in subset]
    if action!='run':checkreports(group)
    start=time.time()
    print(action,group,len(todo),flush=True)
    rows=launch([(t,action) for t in todo],worker,jobs)
    if action=='run':
        assert subset is None
        result=dict(group=group,started=start,completed=time.time(),freeze=sha(ROOT/'frozen.json'),n=len(rows),steps=sum(r['steps'] for r in rows),records=[dict(key=t['key'],sha=sha(folder(t['key'])/'verified.json'))for t in todo])
        if not (ROOT/group/'results.json').exists():dump(ROOT/group/'results.json',result)
    checkreports(group)
    return rows
def checkreports(group):
    p=read(ROOT/group/'results.json')
    assert p['freeze']==sha(ROOT/'frozen.json') and p['n']==len(keys(group))
    assert [list(k)for k in keys(group)]==[r['key'] for r in p['records']]
    for r in p['records']:assert sha(folder(r['key'])/'verified.json')==r['sha']
if __name__=='__main__':
    action=sys.argv[1]
    if action=='freeze':freeze(*sys.argv[2:4])
    elif action in ['run','verify','hash']:
        jobs=int(sys.argv[2])
        for g in (sys.argv[3:] or list(TABLE)):perform(g,action,jobs)
    else:raise ValueError(action)


