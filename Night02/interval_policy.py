from common import *
from paths import mission,new,rng
def double(group,i,leg):
    s,c=mission('Main',group,i,leg)
    s=dict(s,scenario='interval',uid=s['uid'].replace('joint','interval'))
    f=rng(group,i,'interval').uniform
    a=s['events'];chunks=[]
    for k in a[:7]:
        v=c[k['start']:k['end']]
        if k['tag']=='start':v=v[:103]
        if k['tag']=='approach':v=v[:41]
        if k['tag']=='paceIn':v=v[:46]
        chunks.append((k['tag'],v,k['ramp']))
    def add(tag,dest,sec,ramp=False):
        n=round(sec*50)
        v=np.full(n,dest)
        if ramp:v=np.linspace(chunks[-1][1][-1,0],dest,n+1)[1:]
        chunks.append((tag,np.stack([v,0.*v],1),ramp))
    high=a[7]['speed'];add('cruise',high,f(2.22,2.36))
    for j in range(2):
        v=f(1.818,1.821)
        add('toRun',v,f(3.,3.10),True);add('race' if j==0 else 'secondRace',v,f(6.02,6.10))
        add('toWalk',high,f(3.14,3.22),True)
        add('walkAgain',high,f(2.27,2.49) if not j else f(1.16,1.27))
    add('midOut',.926,1.78,True);add('paceOut',.926,1.02)
    add('ease',.458,2.25,True);add('return',.458,.84);add('collect',.264,1.78,True);add('slow',.264,1.41);add('stop',0.,5.8)
    return new(s,chunks)

