from neural import *
BASE=562385+128*320
UNIT=143*44
def blank(orig='models/Bud.npz'):
    d=np.load(orig);w=np.zeros(BASE+64*16*UNIT,'f');P=np.zeros(192)
    w[:BASE]=d['w'][:BASE];P[:61]=d['P'][:61]
    return w,P
def insert(w,P,k,readout,leader,width):
    a=BASE+k*16*UNIT
    m=readout.transpose(0,2,1).reshape(-1)
    w[a:a+len(m)]=m
    P[64+k]=leader;P[128+k]=width
def stage(A,w,P,file,terminal,kw={},width=.88,method=1,selection=None):
    d=np.load(file);q,l,start,goal=(d[k] for k in ('q','l','start','goal'))
    x,y,J=A.derive(q)
    units,K=learn(A,q,l,start,J,y,terminal,knots=16,width=width,method=method,**kw)
    for u,(a,b) in zip(units,segments(l)):
        k=int(l[a,0])
        if selection is None or k in selection:insert(w,P,k,u,l[a,1],width)
    return units
def join(up='tmp/upC9.npz',run='tmp/pair35.npz',down=None,kw={},kwh={},kwd={},orig='models/Bud.npz',jobs=9,savefile=None):
    A=Linear(jobs=jobs);w,P=blank(orig)
    q=np.load(run)['q']
    g0,p0,wt=steady(A,q,**kwh)
    insert(w,P,43,wt,1,.8)
    side=1
    if up:
        side=-np.load(up)['l'][-1,1]
        if side<0:_,p0,_=steady(A,np.roll(q,-len(q)//2,axis=0),**kwh)
        stage(A,w,P,up,p0,**kw)
    if down:
        stage(A,w,P,down,np.diag(1./np.r_[.001,.003,.004,.003,np.full(44,.008),np.full(3,.02),np.full(3,.07),np.full(44,.17),np.full(44,.009)]**2),**kwd)
        P[62]=.00325
    if savefile:save(savefile,w,P)
    return w,P
def evaluate(w,P,count=32,group='Practice',base=0,span=3000,jobs=10,**kw):
    A=Arena.__new__(Arena)
    savepath=D/'tmp'/('assemble%d.npz'%os.getpid())
    save(savepath,w,P)
    A.__init__(savepath,'actorSurge',jobs)
    B=A.bank(count,group=group,base=base,**kw)
    ys=list(A.pool.map(lambda r:A.run(r,n=span),B))
    return A,B,ys
def brief_check(ys):
    z=np.stack([sig(y,19) for y in ys])
    print('finished',len(ys),min(map(len,ys)),max(map(len,ys)))
    for j in range(z.shape[1]):
        print(j+1,int(fail2(z[:,j]).sum()),*brief(z[:,j]))
    print('ascent all',sum(~fail2(z[:,:11]).any(1)),'steady',sum(~fail2(z[:,11:]).any(1)))
    print('first',np.round(z[0,:,0],3))
if __name__=='__main__':
    config=json.loads(os.getenv('CONF','{}'))
    w,P=join(**config,savefile='models/'+sys.argv[1]+'.npz')
    A,B,ys=evaluate(w,P,count=int(os.getenv('COUNT',24)),span=int(os.getenv('LEN',2600)))
    brief_check(ys)
    print('steps',A.steps,A.cost)

