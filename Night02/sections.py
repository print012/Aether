from dp import *
def periodic(path,side):
    q=anchor(None,path,side)
    return np.r_[q[0,:NX],q[-1,NX:]]
def gen(A,part,fast='tmp/pair35.npz',walk='tmp/fw35.npz',mid='tmp/mw35.npz',prior=None):
    # quantized causal L2 tiers. Speed indices rather than elapsed time select a neural expert.
    if part=='down':
        r=A.prefix(0,1,stopid=27)
        q,l=A.traj(r,624);goal=periodic(walk,-l[-1,1]);start=periodic(fast,l[0,1])
    elif part=='mid':
        r=A.prefix(0,1,stopid=50)
        q,l=A.traj(r,368);assert len(segments(l))==5
        v=[1.124,1.082,1.042,1.002,.964,.926]
        for j,(a,b) in enumerate(segments(l)):
            l[a:b,0]=51+j;l[a:b,3:5]=v[j:j+2]
        start=periodic(walk,l[0,1]);goal=periodic(mid,-l[-1,1])
    elif part=='slow':
        r=A.prefix(0,1,stopid=56)
        q,l=A.traj(r,648);assert len(segments(l))==7
        v=[.926,.86,.794,.728,.662,.55,.478,.458]
        for j,(a,b) in enumerate(segments(l)):
            l[a:b,0]=58+j;l[a:b,3:5]=v[j:j+2]
        start=periodic(mid,l[0,1]);goal=np.r_[q[-1,:NX],q[-2,NX:]]
    else:raise ValueError(part)
    q=q[:-1].copy()
    if prior:q=np.load(prior)['q'][:len(q)].copy()
    return q,l,start,goal,q.copy()
if __name__=='__main__':
    tag,part,jobs,iters=sys.argv[1:5]
    A=Linear(jobs=int(jobs));kw=json.loads(os.getenv('KW','{}'));opt=json.loads(os.getenv('OPTS','{}'))
    args=gen(A,part,**kw)
    print(tag,part,kw,opt,[(a,int(args[1][a,0]),b-a)for a,b in segments(args[1])])
    solve(A,*args,tag='tmp/'+tag,itr=int(iters),**opt)

