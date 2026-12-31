from sweep import *
UP=[1,2,3,4,5,6,7,8,9,10,11]
DOWN=list(range(27,16,-1))
def reduce(z):
    return z.mean(-1)+.4*z.max(-1)
def robust(z):return z.mean(-1)+.55*z.max(-1)
def fail(z):
    return (z[...,1]>=.25)|(z[...,2]<30)|(z[...,3]<30)|(z[...,6]<0)|(z[...,10]>0)
class Chain(Study):
    def optimize(self,B,ids,span,cnt,gens=160,sigma=.018,pop=20,batch=5,scale=None,feedback=.15,tag='test',period=10,tail=.08,focus=None,metricfn=None):
        A=self.A;rng=self.rng
        if scale is None:scale=np.ones(cnt)
        if focus is None:focus=np.ones((len(ids),32,10))
        def ev(b):
            y=A.run(b[1],b[0],span)
            return metric(y,cnt,self.cfg) if metricfn is None else metricfn(y,cnt,self.cfg)
        def raw(z):
            e=z[...,0]*scale
            return (e.sum(-1)+.52*e.max(-1))
        def loss(z):return robust(raw(z))
        ids=list(ids);d=len(ids)
        x=view(A.w)[ids].copy().astype(float)
        weights=[A.w.copy() for _ in range(pop+6)]
        def batchrun(cand,bank):
            for j,opt in enumerate(cand):view(weights[j])[ids]=opt
            jobs=[(weights[j],B[i]) for j in range(len(cand)) for i in bank]
            return np.stack(list(A.pool.map(ev,jobs))).reshape(len(cand),len(bank),cnt,20)
        initial=batchrun([x],range(len(B)))[0]
        best=loss(initial);champ=x.copy()
        print('init',tag,ids,round(best,4),stats(initial[:,:1]),flush=True)
        direction=np.zeros_like(x);g0=time.time();old=A.steps;log=[]
        hard=np.argmax(raw(initial));improved=0;stall=0
        for g in range(gens):
            if g%5==0 and (not guard() or (self.path/'stop').exists()):break
            sd=sigma*tail**(g/max(1,gens-1))
            delta=sample(rng,pop//2,d,sd,feedback)*focus
            delta*=np.exp(rng.uniform(-1.35,.68,(pop//2,1,1,1)))
            if g%2:
                for j in range(len(delta)):
                    centre=rng.integers(16);mask=np.abs((np.arange(16)-centre+8)%16-8)
                    delta[j,:,:16]*=np.exp(-.5*(mask/rng.uniform(.55,3.1))**2)[None,:,None]
                    delta[j,:,16:]*=.14
            if g%4==2:
                for j in range(len(delta)):
                    delta[j]*=rng.random((d,1,10))<.25
            if g%3==0:delta[0]=direction*.88
            if g%7==3:delta[0]=direction*2.1
            cand=np.concatenate([x[None],x+delta,x-delta,champ[None]])
            bank=rng.choice(len(B),min(batch,len(B)),replace=False)
            if hard not in bank:bank[0]=hard
            z=batchrun(cand,bank)
            losses=loss(z);order=losses.argsort()
            rank=order[:max(3,pop//5)]
            coeff=np.log(len(rank)+.4)-np.log(1+np.arange(len(rank)));coeff/=coeff.sum()
            # Also try rank-weighted and residual-regression steps before committing.
            elite=np.einsum('n,nijk->ijk',coeff,cand[rank])
            grad=losses[1:pop//2+1]-losses[pop//2+1:pop+1]
            grad=-np.tanh(grad/(np.median(abs(grad))+1e-6))
            gvec=np.einsum('n,nijk->ijk',grad,delta)/(np.linalg.norm(grad)+1e-8)
            extra=[elite,.75*cand[order[0]]+.25*elite,x+.38*gvec,x+.76*gvec+.4*direction]
            z1=batchrun(extra,bank)
            loss1=loss(z1)
            if loss1.min()<losses[order[0]]:new=extra[loss1.argmin()];optz=z1[loss1.argmin()]
            else:new=cand[order[0]];optz=z[order[0]]
            direction=.62*direction+new-x;x=new.copy()
            log.append([g,sd,*losses,*loss1])
            hard=bank[np.argmax(raw(optz))]
            if (g+1)%period==0 or g+1==gens or g==0:
                full=batchrun([x],range(len(B)))[0]
                val=loss(full)
                if val<best:
                    best=val;champ=x.copy();initial=full;improved+=1;stall=0
                    view(A.w)[ids]=champ
                else:
                    stall+=1
                    if val>best*1.15 or stall%2==0:x=champ.copy();direction*=.2
                hard=np.argmax(raw(initial))
                if (g+1)%(period*4)==0 or g==0 or g+1==gens:
                    self.save('current')
                    np.save(self.path/(tag+'_loss.npy'),np.array(log))
                    print(tag,g+1,round(time.time()-g0,2),A.steps-old,round(best,4),stats(initial[:,:1]),int(fail(initial).sum()),improved,flush=True)
        view(A.w)[ids]=champ
        self.save(tag)
        return initial
    def chain(self,B,path,gens=128,sd=.019,pop=20,batch=4,tag='phase'):
        A=self.A
        for i,k in enumerate(path):
            if (self.path/'stop').exists() or not guard():break
            y=A.run(B[0],n=350);bs=blocks(y);n=bs[0][1];n2=bs[1][1]
            assert int(y[0,0])==k,(k,y[0,0])
            self.optimize(B,[k],n2,2,gens,sd,pop,batch,scale=np.array([1.,.084]),tag=tag+str(k),tail=.055)
            B=list(A.pool.map(lambda r:A.run(r,n=n,mode=0,keep=True)[0],B))
        return B
if __name__=='__main__':
    title,start,kind,jobs,*more=sys.argv[1:]
    A=Arena(start,os.getenv('ACTOR','actorFlex'),int(jobs))
    S=Chain(A,title,seed=int(os.getenv('SEED',112)),cfg=np.array([.202,33.,2.11,23.,.20,.13]))
    combine(A,more)
    count=int(os.getenv('BANK',24))
    if kind in ['up','down']:
        path=UP if kind=='up' else DOWN
        B=A.bank(count,stopid=path[0]);S.chain(B,path,gens=int(os.getenv('GEN',140)),sd=float(os.getenv('SD','.021')))
    if kind=='run':
        B=A.bank(count,stopid=43)
        B=list(A.pool.map(lambda r:A.run(r,n=52*6,mode=0,keep=True)[0],B))
        S.cfg=np.array([.205,33.,2.1,24.,.58,.36])
        S.optimize(B,[43],52*7,6,320,.007,20,4,tag='steady',tail=.035)
    S.save('best')
