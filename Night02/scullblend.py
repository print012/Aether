from spindev import *
from paths import steer
def loadparts(A,ph='00000',edge=True,start=True):
    if start:A.w[-NN:]=np.load(DIR/'first.npy')
    if edge:bias(A.w)[15]=np.load(DIR/'Edge/bias.npy')
    for k,j in enumerate(ph):
        if j=='-':layer(A.w[:-NN])[k]=0
        else:layer(A.w[:-NN])[k]=np.load(DIR/('steer%d_%d'%(k+1,int(j)))/'layer.npy')
def probe(A,i,leg,g='Practice',mid=1):
    assert g in ('Practice','Design')
    r=rng(g,i,'combinedTrial').uniform;v=1.805+.244*((i%42+.5)/42.)
    x=A.root(i,leg,g,second=v,sporthold=6.64,hold=6.12,rate=r(.21,.24),brake=r(.204,.232),turnspeed=.307)
    s,c=x[-1],x[-2]
    if mid:s,c=intermission(s,c,i,r)
    s,c=runway(s,c)
    frame=next(e for e in s['events']if e['tag']=='race')
    cut=frame['start']*4-660
    dx,st,_,_=A.run((*x[:2],c,s),n=cut,mode=0,keep=True)[0]
    return dx,st,c,s,cut,frame['end']*4+672-cut,v
def analyze(A,fam='Practice',amps=[0.,.11,.17],mid=1,n=42):
    def one(inp):
        ix,i,l=inp;d,st,c,s,cut,num,v=probe(A,i,l,fam,mid)
        res=[]
        for a in amps:
            cmd=steer(s,c,a*l*(1-2*(i%2)))[1]
            y=A.run((d,st,cmd[cut//4:],s),n=num);sl=y[:,10:14].max(1);j=sl.argmax()
            m=sig(y,max(1,len(blocks(y))-1))[1:]
            q=m[(m[:,10]>=43)&(m[:,10]<=48)]
            h=q[:,1:3].min(initial=120)
            g=y[:,18].min()
            kid=np.bincount(y[:,0].astype('i').clip(0)).argmax()
            res.append([ix,l,v,a,sl[j],int(y[j,0]),j,h,g*1000,kid,num-len(y),y[:,19].max()*1000,int((sl>=.25).sum())])
        return res
    z=np.array(list(A.pool.map(one,[(j,i,l) for j,i in enumerate(range(84,84+n)if fam=='Practice' else range(n)) for l in [1,-1]])))
    for j,a in enumerate(amps):
        r=z[:,j]
        print(fam,a,'pass proxy',np.sum((r[:,4]<.25)&(r[:,7]>=30)&(r[:,8]>0)&(r[:,10]==0)),len(r),'peak',r[:,4].max(),flush=True)
        for k in range(43,49):
            mask=r[:,9]==k
            b=r[mask]
            if len(b):print(k,len(b),np.sum(b[:,4]>=.25),np.round([b[:,4].max(),b[:,7].min(),b[:,8].min(),b[:,10].max()],4),flush=True)
    return z
if __name__=='__main__':
    ph,tag=sys.argv[1:3];g=sys.argv[3]if len(sys.argv)>3 else 'Practice'
    A=Dual(SP,ACT2,jobs=3);loadparts(A,ph)
    z=analyze(A,g,amps=[0.,.099,.135,.176])
    np.save(DIR/(tag+'.npy'),z);dump(DIR/(tag+'.json'),dict(steps=A.steps,seconds=A.cost,fam=g,phases=ph))
