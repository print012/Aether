from feet import *
def geo(x):
    x=np.asarray(x)
    a=x[...,0]-.114;z=x[...,1]
    half=np.arctan2(a,z)
    d=np.hypot(a,z)+.114*np.sin(half)
    v=(43.29-np.sqrt(np.maximum(0,43.29**2-4*37*d/.02)))/(2*37)
    w=2*half/((43.29-37*np.clip(v,.195,.327))*.02)
    return np.stack([v,w],axis=-1)
def task(i,group,n=16,variation=1.):
    seed=int.from_bytes(hashlib.sha256(f'Night02 footprints | {group} | {i}'.encode()).digest()[:7],'little')
    rng=np.random.default_rng(seed)
    # Fixed lane with variable step lengths and alternating curvature. Targets do not move after registration.
    t=np.arange(n)
    f=rng.uniform
    dist=.170+variation*(.009*np.sin(2*np.pi*t/f(6.,10.)+f(0,6.28))+f(-.004,.004,n))
    theta=variation*(.122*np.sin(2*np.pi*t/f(7.,13.)+f(0,6.28))+f(-.018,.018,n))
    return np.stack([dist,theta],1)
def place(s,spec):
    lead=-s[0]
    center=actual(s,-lead)+heading(s[4])@np.array([lead*.057,0])
    h=s[4]
    marks=[]
    for j,(d,angle) in enumerate(spec):
        delta=angle*lead
        center=center+heading(h+.5*delta)@np.array([0.,d])
        h+=delta
        sign=lead*(-1)**j
        marks.append(center+heading(h)@np.array([.057*sign,0.]))
    return np.array(marks)
def feature(x,order=1):
    x=np.asarray(x)
    if order==1:return x
    # Compact second order terms for the target and preceding motion.
    a=x[...,:6];i,j=np.triu_indices(6)
    return np.concatenate([x,a[...,i]*a[...,j]],axis=-1)
def fit(X,U,order=1,ridge=.003,mode='inverse',seed=124):
    x=feature(X,order)
    m=x.mean(0);sd=np.maximum(x.std(0),1.e-6);Xz=(x-m)/sd
    Y=U if mode=='inverse' else U-geo(X)
    if mode=='shuffle':Y=np.random.default_rng(seed).permutation(Y)
    b=Y.mean(0);R=Xz.T@Xz+np.eye(x.shape[-1])*ridge*len(x)
    W=np.linalg.solve(R,Xz.T@(Y-b))
    if mode=='mean':W*=0
    return dict(m=m,sd=sd,W=W,b=b,mode=mode,order=order)
def predict(x,f):
    if f is None:return geo(x)
    a=(feature(x,int(f['order']))-f['m'])/f['sd']
    y=a@f['W']+f['b']
    return y if str(f['mode'])=='inverse' else geo(x)+y
def agent(course,f=None,alpha=1.,angular=1.,mode='guided'):
    marks=None
    def decide(j,s):
        nonlocal marks
        if marks is None:marks=place(s,course)
        dst=marks[j];x=np.r_[local(s,dst),observation(s)]
        a=geo(x);u=a+(predict(x,f)-a)*alpha
        if mode=='dead':
            d,theta=course[j]
            v=(43.29-np.sqrt(43.29**2-4*37*d/.02))/(2*37)
            u=np.array([v,theta*(-1)**j/((43.29-37*v)*.02)])
        u[1]*=-s[0]*angular
        return np.clip(u,[.195,-.397],[.327,.397]),dst
    return decide
def measure(r):
    pos=np.array([actual(s,s[0]) for s in r['post']])
    err=np.linalg.norm(pos-r['markers'],axis=1)*1000
    force=np.array([s[25+int(s[0]<0)] for s in r['post']])
    return np.array([np.mean(err),np.max(err),np.sqrt(np.mean(err**2)),np.mean(err<10),force.min(),r['failed']])
def learn_data(A,num=16,n=28):
    def run(i):
        return A.trial('Memory',i,1-2*(i%2),practice(i,n),num=n)
    rows=list(A.pool.map(run,range(num)))
    X,U=[np.vstack(items)for items in zip(*(make_xy(t)for t in rows))]
    return rows,X,U
def evaluate(A,X,U,modes,n=16,tests=8,variation=1.):
    opts=[]
    for m in modes:
        cfg=m.copy()
        f=fit(X,U,**cfg.pop('fit')) if 'fit' in cfg else None
        opts.append((f,cfg))
    def trial(j):
        i,k=j;course=task(i,'MemDev',n,variation)
        f,cfg=opts[k]
        r=A.trial('MemDev',i,1-2*(i%2),agent(course,f,**cfg),num=n)
        return measure(r)
    rec=np.stack(list(A.pool.map(trial,[(i,k) for i in range(tests)for k in range(len(opts))]))).reshape(tests,len(opts),-1)
    for m,v in zip(modes,rec.transpose(1,0,2)):
        print(m,'mean/max/rms/hit',np.round(v.mean(0),3),'range max',np.round(np.percentile(v[:,1],[0,50,100]),2),flush=True)
    return rec
if __name__=='__main__':
    A=Feet();r,X,U=learn_data(A)
    print('data',X.shape,A.steps,'failed',sum(k['failed'] for k in r),np.std(U-geo(X),0))
    modes=[dict(mode='dead'),{},dict(angular=.8),dict(fit=dict(mode='mean')),dict(fit={}),dict(fit=dict(order=2)),dict(fit=dict(mode='resid')),dict(fit=dict(mode='shuffle'))]
    evaluate(A,X,U,modes)
    print('steps',A.steps,A.cost)

