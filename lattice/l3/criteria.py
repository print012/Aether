from base import *
from paths import *
from courses import ids as course_ids
from base import ahash
def lane(s,c,amount):
    out=c.copy();r=next(e for e in s['events']if e['tag']=='race')
    a=r['start']+20;b=r['end']-55;tau=(np.arange(b-a)+.5)/(b-a)
    out[a:b,1]=amount*np.sin(2*np.pi*tau)
    return {**s,'steering':dict(style='single-sine',peak=abs(amount),rate=amount),'intentSHA':ahash(out)},out
def request(i,group,side):
    gen=rng(group,i,'rate2');r=gen.uniform
    s,c=mission('Main',group,i,side)
    chunks=[];marks=[]
    for ev in s['events']:
        name=ev['tag'];v=c[ev['start']:ev['end']]
        if name=='cruise':v=v[:307]
        if name=='race':
            old=v[0,0];v0=old
            peaks=[r(1.902,1.95),r(1.984,2.035)];gen.shuffle(peaks)
            arr=[]
            seq=[('base',v0,r(.68,.87))]
            for j,q in enumerate(peaks):
                seq.extend([(f'rise{j}',q,r(1.13,1.36)),(f'high{j}',q,r(.55,.72)),(f'drop{j}',v0,r(1.21,1.43)),(f'low{j}',v0,r(.59,.80))])
            for e,g,t in seq:
                n=round(t*50);a=sum(map(len,arr));x=np.zeros((n,2));x[:,0]=np.linspace(old,g,n+1)[1:]
                marks.append(dict(tag=e,start=a,end=a+n,speed=g));arr.append(x);old=g
            v=np.vstack(arr)
        chunks.append((name,v,ev['ramp'] or name=='race'))
    s,c=new(s,chunks)
    return runway({**s,'pacing':marks},c)
def proof_grade(m,x,s,arm):
    def tag(k):return next((v for v in m['measured']if v['tag']==k and v['completed']),None)
    a=tag('intermediate');r=tag('race')
    mid=next((e['speed'] for e in s['events']if e['tag']=='intermediate'),None)
    span=None;lateral=None;end=None;speed=None
    if r:
        left,right=r['a'],r['b'];speed=r['actual']
        ang=np.unwrap(np.arctan2(x[left:right,23],x[left:right,25]))
        span=float(np.degrees(np.ptp(np.convolve(ang,np.ones(52)/52,'valid'))))
        dx=x[left:right,20]-x[left-1,20]
        end=dx[-1]*1000;lateral=max(abs(dx))*1000
    overlap=m['expandedGap']['sinceResetMm']<0 or m['prefixGap']<0 or m['initialGap']<0 or x[:,[6,14]].any()
    okMid=mid is None or (a is not None and abs(a['actual']-mid)<=.075)
    okArc=not arm.endswith(('Lane','Hard')) or (span is not None and span>=8.)
    okLat=not arm.endswith('Lane') or (end is not None and end*np.sign(s['steering']['rate'])>=300)
    okFast=arm!='Dash' or (speed is not None and speed>=2.)
    gates=dict(fromZero=not overlap,middleRequest=okMid,turnRange=okArc,travelSide=okLat,fastTarget=okFast)
    complete=bool(m['mixed']and all(gates.values()))
    assert complete==bool(m['fromReset']and okArc and okMid and okLat and okFast)
    return dict(combined=complete,steady=bool(m['mixed']and okArc and okMid and okLat and okFast),reset=m['fromReset'],stableMixed=m['mixed'],
                clearStart=not bool(overlap),goal=mid,mid=a['actual'] if a else None,velocity=speed,angle=span,lateralMM=lateral,endMM=end,
                passed200=bool(complete and speed>=2.),extra=[k for k,passed in gates.items()if not passed])
def pacing(m,x,request,issued,s):
    q=next((e for e in m['measured']if e['tag']=='race'),None)
    if not q or not q['completed']:return dict(track=False,strict=False)
    a,b=q['a'],q['b'];v=x[a:b,25];r=np.repeat(request[a//4:b//4,0],4);u=np.repeat(issued[a//4:b//4,0],4)
    parts=[dict(**p,actual=v[p['end']*4-60:p['end']*4].mean())for p in s['pacing']]
    highError=max(abs(parts[j]['actual']-parts[j]['speed']) for j in (2,6))
    lift=min(parts[j]['actual']-parts[j-2]['actual'] for j in (2,6))
    rmse=np.mean((v-r)**2)**.5
    ok=bool(highError<=.04 and lift>=.055 and rmse<=.060)
    return dict(track=ok,strict=ok and m['mixed'],rmse=rmse,highError=highError,lift=lift,meanSpeed=v.mean(),maxDeviation=np.max(abs(r-u)),
       meanDeviation=np.mean(abs(r-u)),maxChange=np.max(abs(np.diff(u))),targets=parts)
tempo_request=request
def make_task(task: str, group: str, i: int, side: int):
    """Returns (spec_dict, cmd_array[T,2], race_start_tick, race_end_tick)."""
    assert side in (1, -1)
    if task == 'Clear':
        kinds = ['mixed', 'fast', 'limit', 'transfer', 'restart']
        kind = kinds[i % len(kinds)]
        s, c = course_ids(kind, group, i, side)
        return s, np.ascontiguousarray(c, dtype=np.float64), 0, 0
    elif task == 'Walk':
        s, c = paths.mission('Walk', group, i, side)
        return s, np.ascontiguousarray(c, dtype=np.float64), 0, 0
    elif task == 'Main':
        s, c = paths.mission('Main', group, i, side)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    elif task == 'Dash':
        s, c = paths.mission('Dash', group, i, side)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    elif task == 'Range':
        s, c = paths.mission('Range', group, i % 16, side)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    elif task == 'Span':
        s, c = paths.mission('Span', group, i % 16, side)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    elif task in ('Lane', 'Hard'):
        ii = i % 16
        g = paths.rng(group, ii, 'same-three')
        r = g.uniform
        cfg = paths.WIND['joint'].copy()
        cfg.update(
            second=1.804 + 0.244 * (ii + r(0.15, 0.85)) / 16.0,
            rate=r(0.209, 0.24), brake=r(0.202, 0.234),
            hold=r(6.05, 6.46), sporthold=r(6.56, 7.18),
            dwell=r(1.33, 1.65), turnspeed=0.307,
        )
        s, c = paths.make(group, i, side, **cfg)
        s, c = paths.intermission(s, c, ii, r)
        s, c = paths.runway(s, c)
        direct = side * (1 - 2 * (ii % 2))
        if task == 'Lane':
            s, c = lane(s, c, r(0.095, 0.112) * direct)
        else:
            s, c = paths.steer(s, c, r(0.160, 0.214) * direct)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    elif task == 'Tempo':
        s, c = tempo_request(i, group, side)
        ev = next((e for e in s['events'] if e['tag'] == 'race'), None)
        return s, np.ascontiguousarray(c, dtype=np.float64), (ev['start'] if ev else 0), (ev['end'] if ev else 0)
    else:
        raise ValueError(f'Unknown task: {task}')
