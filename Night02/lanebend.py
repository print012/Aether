from scullblend import *
from metrics import travel
def lane(s,c,amount):
    out=c.copy();r=next(e for e in s['events']if e['tag']=='race')
    a=r['start']+20;b=r['end']-55;tau=(np.arange(b-a)+.5)/(b-a)
    out[a:b,1]=amount*np.sin(2*np.pi*tau)
    return {**s,'steering':dict(style='single-sine',peak=abs(amount),rate=amount),'intentSHA':ahash(out)},out
def test(ph,tag,count=42,g='Practice'):
    assert g in ('Practice','Design')
    A=Dual(SP,ACT2,jobs=3);loadparts(A,ph)
    amps=[.065,.081,.102,.135]
    def task(j):
        i=j//2;leg=1-2*(j%2)
        d,st,c,s,cut,num,v=probe(A,84+i if g=='Practice'else i,leg,g)
        z=[]
        for a in amps:
            ss,cmd=lane(s,c,a*leg*(1-2*(i%2)))
            y=A.run((d,st,cmd[cut//4:],ss),n=num);sl=y[:,10:14].max(1);x=sl.argmax()
            m=sig(y,max(1,len(blocks(y))-1))[1:];q=m[(m[:,10]>=43)&(m[:,10]<=48)]
            h=q[:,1:3].min(initial=120);gap=y[:,18].min()
            kid=np.bincount(y[:,0].astype('i').clip(0)).argmax()
            t0=660;t1=len(y)-672
            angle=np.ptp(np.convolve(np.unwrap(np.arctan2(y[t0:t1,6],y[t0:t1,5])),np.ones(52)/52,'valid'))*180/np.pi if t1>t0+52 else -1
            z.append([i,leg,v,a,sl[x],int(y[x,0]),x,h,gap*1000,kid,num-len(y),y[:,19].max()*1000,int((sl>=.25).sum()),angle])
        return z
    z=np.stack(list(A.pool.map(task,range(2*count))))
    for j,a in enumerate(amps):
        r=z[:,j];good=(r[:,4]<.25)&(r[:,7]>=30)&(r[:,8]>0)&(r[:,10]==0)
        print(g,ph,a,'proxy good',good.sum(),len(r),'per bin',[(k,np.sum(good[r[:,9]==k]),np.sum(r[:,9]==k))for k in range(43,49)],'angle',np.round(np.percentile(r[:,13],[0,50,100]),3),flush=True)
    np.save(DIR/(tag+'.npy'),z);dump(DIR/(tag+'.json'),dict(steps=A.steps,seconds=A.cost,fam=g,phases=ph,amps=amps))
if __name__=='__main__':test(*sys.argv[1:3])
