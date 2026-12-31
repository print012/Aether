from stones import *
from strict import mixed
from fastdeploy import execute
from collections import Counter
def combine_spec(r):
    s=r['spec'].copy()
    if s['scenario']=='relayMarks':return s
    ev=s['events'];assert ev[1]['tag']=='approach'
    assert all(v['rate']==0 and v['speed']==.222 for v in ev[1:6])
    s['events']=ev[:1]+[dict(ev[1],tag='start',end=ev[5]['end'])]+ev[6:]
    return s
def assess_foot(r,raw,m):
    # Agreed ankle frame of foot_l/foot_r at the end of the designated command step.
    x=raw['raw'];marks=r['markers']
    rows=[]
    for j,ev in enumerate(q for q in r['spec']['events'] if q['tag']=='mark'):
        k=int(r['post'][j,0]<0)
        t=ev['end']*4-1
        if t>=len(x):break
        cols=slice(29+k*3,32+k*3,2)
        assert np.max(np.abs(x[t-1,cols]-r['post'][j,12+2*k:14+2*k]))<1e-12
        pre=ev['start']*4-2
        assert np.max(np.abs(x[pre,29:35].reshape(2,3)[:,::2].reshape(-1)-r['pre'][j,12:16]))<1e-12
        pt=x[t,cols];goal=marks[j];err=(pt-goal)*1000
        force=x[t,[k,8+k]].min()
        step=next((a for a in m['steps'] if a['cycle']==int(r['post'][j,1]) and a['side']=='LR'[k]),None)
        loaded=bool(force>=30 and step and step['land']<=t)
        rows.append(dict(index=j,side='LR'[k],t=t,target=goal,actual=pt,dx=err[0],dz=err[1],mm=np.linalg.norm(err),load=force,loaded=loaded))
    err=np.array([z['mm'] for z in rows])
    return dict(records=rows,n=len(rows),mean=err.mean() if len(err) else None,max=err.max(initial=0),hits=sum(r['loaded'] and r['mm']<=5 for r in rows),
        loaded=sum(r['loaded'] for r in rows),pass5=bool(len(rows)==16 and all(r['loaded'] and r['mm']<=5 for r in rows) and m['mixed']))
def see():
    path='models/Inlet/best.npz';A=Feet(path);rows,X,U=learn_data(A)
    for i in range(4):
        spec=task(i,'MemDev')
        f=fit(X,U,order=2)
        r=A.trial('MemDev',i,1,agent(spec,f),num=16)
        s=combine_spec(r)
        raw=execute(A.e,path,'actorLight',s,r['cmd'])
        m=mixed(raw,s)
        info=assess_foot(r,raw,m)
        print(i,m['mixedFailures'],m['vRMSE'],m['yawRMSE'],m['errorEnd'],m['minClear'],m['minLift'],m['minProg'],m['rollPeakMM'],m['geometryGap'],m['stepErrors'][:4],info['max'],info['hits'],info['loaded'],info['pass5'],flush=True)
if __name__=='__main__':see()

