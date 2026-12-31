from shelter import *
from paths import intermission,rng,new
def trials(A,i,leg):
    k=i-84;v=1.805+.244*(k+.5)/42.
    r=A.root(i,leg,'Practice',second=v,sporthold=6.6,hold=6.15,rate=.228,brake=.222,turnspeed=.307)
    s,c=intermission(r[-1],r[-2],k,rng('Practice',i,'spin').uniform);s,c=runway(s,c)
    ev=next(e for e in s['events']if e['tag']=='race')
    start=ev['start']*4-652;length=ev['end']*4+680-start
    d,st,cmd,info=A.run((*r[:2],c,s),n=start,mode=0,keep=True)[0]
    y=A.run((d,st,cmd,info),n=length);sl=y[:,10:14].max(1);j=sl.argmax()
    hit=np.flatnonzero(sl>=.25)
    return dict(i=i,leg=leg,speed=v,duration=len(y),peak=sl[j],index=int(j),head=int(y[j,0]),over=len(hit),phase=y[j,1],times=sorted({int(n)for n in y[hit,0]}))
def run():
    A=Dual(SP,ACT2,jobs=3);A.w[-NN:]=np.load(DIR/'first.npy')
    z=list(A.pool.map(lambda u:trials(A,*u),[(i,j)for i in range(84,126)for j in [1,-1]]))
    dump(DIR/'practice_speed.json',dict(rows=z,steps=A.steps,seconds=A.cost))
    print('practice',sum(r['over']==0 for r in z),len(z),'failures',[(r['i'],r['leg'],round(r['speed'],3),r['head'],round(r['peak'],4),r['index'])for r in z if r['over']])
if __name__=='__main__':run()

