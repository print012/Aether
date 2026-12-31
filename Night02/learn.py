from arena import *
fitness=ct.CDLL(str(build('fitness')))
def view(w):return w[562385:].reshape(-1,32,10)
CFG=np.array([.201,33.2,2.14,23.,.27,.13])
def metric(y,cnt,cfg=CFG):
    z=np.zeros((cnt,20));z[:,0]=500.
    fitness.losses(*map(addr,[y,len(y),cnt,z,cfg]))
    return z
def stats(z):
    zz=z.reshape(-1,20)
    return [round(float(v),3) for v in [zz[:,0].mean(),zz[:,0].max(),zz[:,1].max(),zz[:,2].min(),zz[:,3].min(),zz[:,4].max(),zz[:,5].max(),zz[:,6].min(),zz[:,7].mean(),zz[:,8].mean(),zz[:,9].mean()]]
def sample(rng,n,d,sd,feedback=.18):
    # Smooth, mirrored, phase-local and instantaneous state directions
    noise=rng.standard_normal((n,d,32,10))
    noise[:,:,16:,:]*=feedback
    noise[:,:,16:,:]*=np.array([1,1,1,.33,.67,.67,.85,.7,.4,.4,.38,.6,.6,.6,.35,.5])[None,None,:,None]
    noise*=np.array([1.,.6,.6,1.,.95,.65,.60,.55,.32,.46])
    noise*=sd
    return noise
class Study:
    def __init__(self,A,title,seed=2401,cfg=CFG):
        self.A=A;self.path=D/'models'/title;self.path.mkdir(exist_ok=False)
        self.rng=np.random.default_rng(seed);self.start=time.time();self.cfg=cfg.copy()
        dump(self.path/'settings.json',dict(argv=sys.argv,start=self.start,seed=seed,cfg=cfg,initial=hashlib.sha256(A.w.tobytes()).hexdigest(),actor=sha(A.actor+'.c')))
    def save(self,tag):
        save(self.path/(tag+'.npz'),self.A.w,self.A.P)
        dump(self.path/'cost.json',dict(steps=self.A.steps,calls=self.A.n,seconds=time.time()-self.start,workerSeconds=self.A.cost,utc=time.time()))
    def test(self,B,w,span,cnt):
        ys=list(self.A.pool.map(lambda r:self.A.run(r,w,span),B))
        return np.stack([metric(y,cnt,self.cfg) for y in ys])
    def search(self,B,ids,span,cnt,gens=128,sigma=.012,pop=24,batch=4,scale=None,feedback=.18,tag='evolve',period=16,tail=.12):
        A=self.A;rng=self.rng
        if scale is None:scale=np.ones(cnt)
        def loss(z):
            v=z[:,:,:,0]*scale
            cost=v.sum(2)+.38*v.max(2)
            return cost.mean(1)+.55*cost.max(1)
        ids=list(ids);d=len(ids)
        x=view(A.w)[ids].copy().astype(float)
        initial=self.test(B,A.w,span,cnt)
        best=loss(initial[None])[0];champ=x.copy()
        print('init',tag,ids,best,stats(initial),flush=True)
        zdir=np.zeros_like(x)
        g0=time.time();old=A.steps;log=[]
        for g in range(gens):
            if g%5==0 and (not guard() or (self.path/'stop').exists()):break
            sd=sigma*tail**(g/max(1,gens-1))
            delta=sample(rng,pop//2,d,sd,feedback)
            delta*=np.exp(rng.uniform(-.8,.6,(pop//2,1,1,1)))
            if g%3==1 and d>1:
                mask=rng.random((pop//2,d))<.6
                mask[np.arange(pop//2),rng.integers(d,size=pop//2)]=True
                delta*=mask[:,:,None,None]
            if g%2:delta[0]=zdir*.92
            cand=np.concatenate([x[None],x+delta,x-delta,champ[None]])
            bank=rng.choice(len(B),min(batch,len(B)),replace=False)
            weights=[]
            for trial in cand:
                w=A.w.copy();view(w)[ids]=trial;weights.append(w)
            jobs=[(w,B[i]) for w in weights for i in bank]
            z=np.stack(list(A.pool.map(lambda j:metric(A.run(j[1],j[0],span),cnt,self.cfg),jobs))).reshape(len(cand),len(bank),cnt,20)
            losses=loss(z);order=losses.argsort()
            rank=order[:max(3,pop//5)]
            coeff=np.log(len(rank)+.4)-np.log(1+np.arange(len(rank)));coeff/=coeff.sum()
            if losses[order[0]]<losses[0]:
                new=.52*cand[order[0]]+.48*np.einsum('n,nijk->ijk',coeff,cand[rank])
            else:new=.86*x+.14*np.einsum('n,nijk->ijk',coeff,cand[rank])
            zdir=.62*zdir+new-x;x=new
            log.append([g,sd,*losses])
            if (g+1)%period==0 or g+1==gens or g==0:
                candidates=[x,cand[order[0]]]
                for opt in candidates:
                    view(A.w)[ids]=opt
                    full=self.test(B,A.w,span,cnt)
                    val=loss(full[None])[0]
                    if val<best:best=val;champ=opt.copy();initial=full
                view(A.w)[ids]=champ
                if val>best*1.21 or (g+1)%(period*2)==0:x=champ.copy();zdir*=.46
                self.save('current')
                np.save(self.path/(tag+'_loss.npy'),np.array(log))
                print(tag,g+1,round(time.time()-g0,2),A.steps-old,round(best,3),stats(initial),flush=True)
        view(A.w)[ids]=champ
        self.save(tag)
        return initial
def main():
    title,start,kind,*rest=sys.argv[1:]
    A=Arena(start,jobs=int(rest[0]) if rest else 14);S=Study(A,title)
    if kind=='race':
        B=A.bank(18,stopid=43)
        S.search(B,[43],52*8,7,260,.009,24,4,tag='race',period=12,tail=.07)
    if kind=='climb':
        B=A.bank(20)
        lengths=[68,64,60,60,56,52,52,52,52,52,52,52,52,52,52]
        for i in range(0,11,2):
            ids=list(range(i+1,min(i+4,12)))
            m=4
            S.search(B,ids,sum(lengths[i:i+m+1]),m,150,.014,24,4,scale=np.array([1.,.95,.58,.28]),tag='step%d'%i,period=15,tail=.095)
            B=list(A.pool.map(lambda r:A.run(r,n=sum(lengths[i:i+2]),mode=0,keep=True)[0],B))
    S.save('best')
if __name__=='__main__':main()

