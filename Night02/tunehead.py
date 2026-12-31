from streams import *
def bias(w):return w[BASE:BASE+80*32*143*44].reshape(-1,32,143,44)[:,:,-1,:]
def adapt(A,B,k,n,title,gens=100,sd=.00065,start=0,end=10,sz=24,seed=2004,validate=None,target=.203):
    rng=np.random.default_rng(seed)
    bw=bias(A.w)[k]
    x=bw.copy().astype(float);path=D/'models'/title;path.mkdir(exist_ok=False)
    t=time.time();old=A.steps
    dump(path/'settings.json',dict(start=t,argv=sys.argv,seed=seed,k=k,n=n,gens=gens,sd=sd,startUnit=start,endUnit=end,sz=sz,target=target))
    cols=np.r_[0:3,30:44]
    startW=bw.copy()
    def ev(arg):
        idx,r=arg
        if not hasattr(A.local,'working'):A.local.working=A.w.copy()
        w=A.local.working
        bias(w)[k]=idx
        y=A.run(r,w,n);zt=sig(y,1)[0]
        return [len(y),y[:,10:14].max(),y[:,32].max(),zt[1],zt[2],zt[5],zt[11],zt[6],zt[9],y[:,19].max(),y[:,8:10].sum(1).max()/441.405855]
    def loss(m):
        m=np.moveaxis(m,-1,0);d= np.maximum
        return (n-m[0])*100.+(d(0.,(m[1]-target)/.025))**2+3.*d(0.,(m[1]-.235)/.023)**2+.055*d(0.,m[2]-.222)**2/.06**2+.16*(m[1]/.2)**2+d(0.,(32.-m[3])/1.5)**2+d(0.,(32.-m[4])/1.5)**2+d(0.,(6.-m[5])/3)**2+d(0.,(m[6]-53)/5.)**2+.18*(m[10]/2.)**2
    def run(options,bank):
        z=np.stack(list(A.pool.map(ev,[(opt,r) for opt in options for r in bank]))).reshape(len(options),len(bank),-1)
        f=loss(z)
        return f.mean(1)+.57*f.max(1)+.034*np.sum(((options-startW)/.006)**2,axis=(1,2)),z
    def info(z):
        return np.round([z[:,1].max(),z[:,2].max(),z[:,3].min(),z[:,4].min(),z[:,5].min(),z[:,6].max(),z[:,10].max()],4)
    if validate is None:validate=B
    best,z=run(np.array([x]),validate);best=best[0];rec=z[0];opt=x.copy()
    print('initial',k,best,info(rec),flush=True)
    direction=0.;log=[];hard=0
    for g in range(gens):
        if g%5==0 and (not guard() or (path/'stop').exists()):break
        batch=list(rng.choice(len(B),min(len(B),6),replace=False))
        if len(B)>6 and hard not in batch:batch[0]=hard
        bank=[B[i] for i in batch]
        norm=sd*.065**(g/gens)
        d=np.zeros((sz//2,32,44))
        d[:,start:end,:][:,:,cols]=rng.standard_normal((len(d),end-start,len(cols)))*norm
        d*=np.exp(rng.uniform(-1.,.9,(len(d),1,1)))
        if g%3==1:d*=rng.random((len(d),1,44))<.35
        if g%2==1:d[0]=direction
        candidates=np.concatenate([x[None],x+d,x-d,opt[None]])
        val,z=run(candidates,bank);o=val.argsort()
        elite=candidates[o[:4]].mean(0)
        extra=np.array([elite,.4*elite+.6*candidates[o[0]],x+direction*.75+(elite-x),x+(candidates[o[0]]-x)*1.84])
        val2,z2=run(extra,bank)
        if val2.min()<val.min():new=extra[val2.argmin()];state=z2[val2.argmin()]
        else:new=candidates[o[0]];state=z[o[0]]
        hard=batch[loss(state).argmax()]
        direction=.52*direction+new-x;x=new.copy()
        log.append([g,*val,*val2])
        if g%6==0 or g==gens-1:
            val,z=run(np.array([x]),validate)
            if val[0]<best:best=val[0];rec=z[0];opt=x.copy();bw[:]=x;np.save(path/'bias.npy',bw)
            else:x=opt.copy();direction*=.22
            if g%18==0 or g==gens-1:print(g,round(time.time()-t,2),A.steps-old,round(best,4),info(rec),flush=True)
            np.save(path/'history.npy',np.array(log))
    bw[:]=opt
    save(path/'best.npz',A.w,A.P)
    dump(path/'cost.json',dict(steps=A.steps,local=A.steps-old,n=A.n,worker=A.cost,wall=time.time()-t))
    return best
if __name__=='__main__':
    title,wp,gate,workers=sys.argv[1:5]
    k=int(gate);A=Arena(wp,os.getenv('ACTOR','actorLake'),int(workers))
    if k==63:
        bank=A.bank(6,stopid=k)
        adapt(A,bank[:2],k,175,title,75,.00115,0,9,30,validate=bank)
    elif k==1:
        bank=A.bank(56,stopid=1)
        adapt(A,bank,k,126,title,165,.00091,0,13,24)


