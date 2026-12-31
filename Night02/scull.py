"""Purely additive offline study. The initial Gail release and its records are never modified."""
from momentum import create
from dual import *
from paths import steer as bend,runway
from racebridge import SPEED
ACT='actorScull';DIR=D/'models/Scull'
WIDTH=64*8*44
HEAD=BASE+80*32*UNIT+3200
WP=DIR/'share.npz'
def bundle():
    assert not WP.exists()
    DIR.mkdir(exist_ok=True)
    text=(D/'actorGale.c').read_text(encoding='utf8')
    expr='NEWVEC+3200+64*8*44+71*CENTRES*UNIT+3*CENTRES*44+960'
    needle='if(id==43 && omega!=0.)'
    assert text.count(needle)==text.count(expr)==1 and 'w+NEWVEC+3200+h*8*44' in text
    text=text.replace(expr,expr+'+5*64*8*44').replace(needle,'if(id>=43 && id<=48 && omega!=0.)')
    text=text.replace('w+NEWVEC+3200+h*8*44','(id==43?w+NEWVEC+3200:w+'+expr+'+(id-44)*64*8*44)+h*8*44')
    create(text,ACT)
    d=np.load('models/Gale.npz');w=d['w']
    print('arclayer',HEAD,len(w),'expected',HEAD+64*8*44+71*32*UNIT+3*32*44+960)
    assert len(w)==HEAD+64*8*44+71*32*UNIT+3*32*44+960
    save(WP,np.r_[w,np.tile(w[HEAD:HEAD+WIDTH],5)],d['P'])
def layer(w):
    return w[-WIDTH*5:].reshape(5,64,8,44)
def init(A,k,i,leg,group='Practice',hold=6.69):
    assert group in ['Practice','Design']
    r=A.root(i,leg,group,second=SPEED[k],sporthold=hold,rate=.228,brake=.222)
    ev=next(x for x in r[-1]['events']if x['tag']=='race')
    at=4*ev['start']
    d,s,c,info=A.run(r,n=at,mode=0,keep=True)[0]
    # A fully causal curve instruction is supplied to the ordinary L2.
    return d,s,c,dict(info,events=[dict(ev,start=0,end=ev['end']-ev['start'])])
def profile(b,amount,shift=0):
    d,s,c,info=b
    x=info['events'][0];total=x['end']*4
    z,cmd=bend(info,c,amount)
    return (d,s,np.ascontiguousarray(cmd[:total//4+shift]),z)
def grade(y,n,k):
    z=sig(y,max(0,len(blocks(y))-1))
    g=z[z[:,10]==43+k]
    if not len(g):return np.array([len(y),10,-10,-10,20,0,1000,1000,1000,0,0])
    a=y[y[:,0]==43+k];v=np.unwrap(a[:,24])
    return np.array([len(y),g[:,0].max(),g[:,1:3].min(),g[:,5].min(),g[:,3].max(),g[:,6].mean(),
                   np.log1p(np.maximum(g[:,0]-.216,0)**2/.023**2).sum(),g[:,9].sum(),np.sum(g[:,7]<5),np.ptp(v)*180/np.pi,len(g)])
def assess(A,B,k,label,amps=(0.,.045,.09,.15,.21),shift=0):
    todo=[profile(b,a*(1-2*(j%2)),shift) for a in amps for j,b in enumerate(B)]
    def work(u):
        n=4*len(u[2])
        return grade(A.run(u,n=n),n,k)
    z=np.stack(list(A.pool.map(work,todo))).reshape(len(amps),len(B),-1)
    for amp,q in zip(amps,z):print(label,k,amp,*np.round([q[:,0].min(),q[:,1].max(),q[:,2].min(),q[:,3].min(),q[:,4].max(),q[:,5].mean(),q[:,7].max(),q[:,8].max(),q[:,9].mean(),q[:,10].min()],4),flush=True)
    return z
if __name__=='__main__':
    if 'bundle' in sys.argv:bundle()
    A=Dual(WP,ACT,jobs=5)
    old=layer(A.w)[0].copy()
    for k in range(1,6):
        B=list(A.pool.map(lambda j:init(A,k,64+j//2,1-2*(j%2)),range(4)))
        assess(A,B,k,'share')
        layer(A.w)[k-1]=0
        assess(A,B,k,'base',(.045,.09,.15,.21))
        layer(A.w)[k-1]=old
    dump(DIR/'dev0.json',dict(steps=A.steps,cpu=A.cost))
