"""Constrained trajectory and feedback fitting on actual MuJoCo derivatives. Offline only."""
from feedback import *
from scipy.linalg.lapack import dposv
b0=np.arange(NU)
ix=np.arange(ND)
def ric(J,C,c,diff,ru,rr,terminal,x0,retK=False):
    # Cooperating value function in [physical state,previous controls], control=absolute next command
    n=len(J);P,p=terminal
    Ks=np.empty((n,NU,ND+1));D=J[:,:NX]
    C0=np.empty((ND,ND));v=np.empty(ND)
    for t in range(n-1,-1,-1):
        Z=D[t];e=diff[t]
        outer=Z.T@P[:NX]
        C0[:]=C[t]
        C0[:,NX:]+=outer[:,NX:]
        C0[NX:,:]+=outer[:,NX:].T
        C0[NX:,NX:]+=P[NX:,NX:]
        C0+=outer[:,:NX]@Z
        tmp=p+P[:,:NX]@e
        v[:]=c[t]+Z.T@tmp[:NX]
        v[NX:]+=tmp[NX:]+rr[t]
        H=C0[NX:,NX:].copy();H[b0,b0]+=ru[t]
        rhs=np.zeros((NU,ND+1))
        rhs[:,:NX]=C0[NX:,:NX];rhs[b0,NX+b0]=-ru[t];rhs[:,-1]=v[NX:]
        _,k,info=dposv(H,-rhs,overwrite_a=True,overwrite_b=True)
        if info:raise ValueError((info,t))
        Ks[t]=k
        Y=rhs[:,:ND].T@k
        P=Y[:,:ND].copy();p=Y[:,-1].copy()
        P[:NX,:NX]+=C0[:NX,:NX]
        P[NX+b0,NX+b0]+=ru[t]
        P=(P+P.T)*.5
        p[:NX]+=v[:NX];p[NX:]-=rr[t]
    if retK:return Ks,P,p
    h=np.ones(ND+1);h[:ND]=x0
    plan=np.empty((n,ND))
    for t in range(n):
        plan[t,:NX]=h[:NX];plan[t,NX:]=Ks[t]@h
        h[:NX]=D[t]@plan[t]+diff[t]
        h[NX:ND]=plan[t,NX:]
    return plan,h[:ND]
def anchor(A,path='tmp/pair35.npz',first=1):
    q=np.load(path)['q']
    if first<0:q=np.roll(q,-len(q)//2,axis=0)
    return q
def initial(A,first=1,mode='up',index=0,wp='tmp/pair35.npz',**kw):
    stopid=1 if mode=='up' else 27
    r=A.prefix(index,first,stopid=stopid,**kw)
    qt,lab=A.traj(r,1100)
    j=np.flatnonzero(lab[:,0]==(43 if mode=='up' else 49))[0]
    q=qt[:j].copy()
    if mode=='up':
        high=anchor(A,wp,lab[j,1]);start=np.r_[q[0,:NX],r[0].ctrl];target=np.r_[high[0,:NX],high[-1,NX:]]
    else:
        high=anchor(A,wp,lab[0,1]);start=np.r_[high[0,:NX],high[-1,NX:]]
        target=np.r_[qt[j,:NX],q[-1,NX:]]
    return q,lab[:j],start,target
def segments(l):
    a=np.r_[np.flatnonzero(l[:,2]==0.),len(l)]
    return list(zip(a[:-1],a[1:]))
def du(q,start):
    return np.diff(np.vstack([start[NX:],q[:,NX:]]),axis=0)
def obs_summary(q,y,l,start):
    low=y[:,:12].reshape(-1,2,6).min(2)
    hs=[];vs=[];places=[];roms=[];lifts=[];events=[]
    world=np.r_[np.zeros((1,2)),.005*np.cumsum(q[1:,[48,50]],axis=0)]
    for a,b in segments(l):
        s=int(l[a,1]<0);other=1-s
        j=a+low[a:b,s].argmax();hs.append(low[j,s]);vs.append(y[a:b,20].mean())
        lift=y[a:b,12+s].max()
        off=next((z for z in range(a,b) if y[z,28+s]<.01133),b)
        lifts.append(lift-y[max(0,off-15),12+s])
        land=next((z for z in range(b,min(len(y),b+40)) if y[z,28+s]>.01133),len(y))
        u=land+15
        if u<len(y):
            d=world[u]-world[j]+y[u,[14+s,16+s]]-y[j,[14+other,16+other]]
            vel=l[a,4];cad= max(13,int(22.49-(vel-.718)/.091)) if vel>1.135 else max(13,int(22.49-(vel-.733)/.079))
            d-=np.array([l[a,1]*.114,vel*cad*.02])
            places.append(np.linalg.norm(d));events.append((j,u,s,d))
        roms.append(np.degrees(np.ptp(q[a:b+(b-a),37+7*s])))
    return np.array(hs),np.array(vs),np.array(lifts),np.array(places),np.array(roms),events
def objective(A,q,y,ref,l,start,goal,slip=.197,clear=.034,par=.00016,force=2.18,motion=21.,amp=.65,weight=1.,act=.01241,dev=.00009,boost=1.,post=False):
    n=len(q);u=q[:,NX:];v=du(q,start)
    ranges=segments(l)
    # Diagonal residuals, active hinge terms and mixed derivative terms
    Wy=np.zeros_like(y);Ry=np.zeros_like(y);Wq=np.zeros_like(q);Rq=np.zeros_like(q)
    def add(W,R,col,err,sd,mask=None):
        w=(1./sd)**2
        if mask is not None:w=w*mask
        W[:,col]+=w;R[:,col]+=err*w
        return np.sum(w*err**2)
    def ym(col,target,sd,sel=None):return add(Wy,Ry,col,y[:,col]-target,sd,sel)
    def qm(col,target,sd,sel=None):return add(Wq,Rq,col,q[:,col]-target,sd,sel)
    slope=l[:,3]*(1-l[:,2])+l[:,4]*l[:,2]
    total=0
    std=np.r_[.033,.043,.032,.033,np.full(44,.16),.35,.48,.35,np.full(3,1.5),np.full(44,3.8),np.full(44,.18)]
    total+=qm(slice(None),ref,std/weight)
    total+=ym(20,slope,.072)
    total+=ym(19,0,.53/amp)
    total+=ym(24,0,.121)
    total+=ym(25,0,.195)
    total+=ym(slice(30,34),slip,.023,y[:,30:34]>slip)
    total+=ym(slice(30,34),.224,.011,y[:,30:34]>.224)
    total+=ym(slice(56,68),.238,.068,y[:,56:68]>.238)
    total+=ym(slice(28,30),force,.282/amp,y[:,28:30]>force)
    total+=ym(slice(0,12),-.008,.0022/amp,y[:,:12]<-.008)
    total+=ym(26,.009,.003,y[:,26]<.009)
    total+=ym(26,.003,.0015,y[:,26]<.003)
    # A signed margin on all collision box vertices, including additional corner strikes.
    col=y[:,72:]
    total+=ym(slice(72,None),np.where(col>=0,par,-par),.000098,np.abs(col)<par)
    h,vs,lifts,places,roms,events=obs_summary(q,y,l,start)
    def row_y(t,c,value,sd):
        err=y[t,c]-value
        Wy[t,c]+=1./sd**2;Ry[t,c]+=err/sd**2
        return np.sum(err**2)/sd**2
    def row_q(t,c,value,sd):
        err=q[t,c]-value
        Wq[t,c]+=1./sd**2;Rq[t,c]+=err/sd**2
        return np.sum(err**2)/sd**2
    for index,(a,b) in enumerate(ranges):
        s=int(l[a,1]<0);k=6*s
        j=a+y[a:b,k:k+6].min(1).argmax()
        for c0 in range(k,k+6):
            if y[j,c0]<clear:total+=row_y(j,c0,clear,.0015)
        if lifts[index]<clear:
            t=a+np.argmax(y[a:b,12+s]);total+=row_y(t,12+s,y[t,12+s]+clear-lifts[index],.0018)
        if roms[index]<motion:
            col=37+7*s
            window=q[a:b+(b-a),col]
            t1=a+window.argmax();t0=a+window.argmin()
            aim=min(.621,q[t1,col]+.35*np.radians(motion-roms[index]))
            total+=row_q(t1,col,aim,.048/amp)
            total+=row_q(t0,col,aim-np.radians(motion),.048/amp)
    for j,u0,s,d in events:
        dist=np.linalg.norm(d)
        if dist>.046:
            delta=d*(.5*(dist-.046)/dist)
            total+=row_y(j,[15-s,17-s],y[j,[15-s,17-s]]+delta,.0044)
            total+=row_y(u0,[14+s,16+s],y[u0,[14+s,16+s]]-delta,.0044)
    return total,Wq,Rq,Wy,Ry
def terminal(q,x,goal,endw=1.):
    std=np.r_[.00025,.0007,.0009,.0008,np.full(44,.0025),np.full(3,.004),np.full(3,.014),np.full(44,.041),np.full(44,.0024)]
    e=np.r_[x[-1],q[-1,NX:]]-goal
    w=(endw/std)**2
    return np.sum(e**2*w),(np.diag(w),w*e),e
def boxes(q,start,A,rate,sd,shift=None):
    u=q[:,NX:];v=du(q,start)
    if shift is None:sh=0.;sdif=0.
    else:sh=shift[:,NX:];sdif=du(shift,np.zeros(ND))
    uk=np.clip(u+sh,A.e.lo+.00004,A.e.hi-.00004)
    vk=np.clip(v+sdif,-rate,rate)
    uw=(uk!=u+sh)*(.68/sd)**2
    vw=(vk!=v+sdif)*(1./sd)**2
    return np.sum(uw*(u-uk)**2)+np.sum(vw*(v-vk)**2),uw,(u-uk)*uw,vw,(v-vk)*vw
def physical_defect(q,x,start):
    dt=np.r_[start[None,:NX]-q[:1,:NX],x[:-1]-q[1:,:NX]]
    return np.sum((dt[:,:48]/.00014)**2)+np.sum((dt[:,48:]/.017)**2)
def diagnosis(q,x,y,l,start,goal):
    h,vs,lift,place,roms,ev=obs_summary(q,y,l,start)
    _,_,err=terminal(q,x,goal)
    return np.round([np.max(abs(du(q,start)))*1000,y[:,30:34].max(),h.min()*1e3,lift.min()*1e3,place.max(initial=0)*1000,y[:,26].min()*1000,
                     y[:,28:30].max(),-y[:,:12].min()*1000,y[:,20].mean(),abs(err[:48]).max()*1000,abs(err[NX:]).max()*1000],4)
def solve(A,q,l,start,goal,ref,itr=60,tag='tmp/sqp',opts={},endw=.5,reg=.14,rate=.01239,sd=.000076,inner=4):
    n=len(q);begin=time.perf_counter();costs=[]
    dev=np.r_[.003,.004,.004,.004,np.full(44,.014),np.full(3,.05),np.full(3,.19),np.full(44,.35),np.full(44,.013)]
    initerr=np.r_[start[:NX]-q[0,:NX],np.zeros(NU)]
    def value(q,x,y):
        f=objective(A,q,y,ref,l,start,goal,**opts)[0]
        g=terminal(q,x,goal,endw)[0];h=boxes(q,start,A,rate,sd)[0]
        z=physical_defect(q,x,start)
        return np.array([f,g,h,z])
    for i in range(itr):
        if not guard():break
        x,y,J=A.derive(q)
        f,Wq,Rq,Wy,Ry=objective(A,q,y,ref,l,start,goal,**opts)
        g,pterm,e=terminal(q,x,goal,endw)
        h,uw,ur,vw,vr=boxes(q,start,A,rate,sd)
        score=np.array([f,g,h,physical_defect(q,x,start)])
        c=Rq+(J[:,NX:].transpose(0,2,1)@Ry[...,None]).squeeze(-1)
        C=J[:,NX:].transpose(0,2,1)@(J[:,NX:]*Wy[...,None])
        C[:,ix,ix]+=Wq+(reg/dev)**2
        diff=np.zeros_like(x);diff[:-1]=x[:-1]-q[1:,:NX]
        initerr[:NX]=start[:NX]-q[0,:NX]
        def line(cur,delta):
            # exact line search for the locally linearized slew/box penalties
            g0=delta[:,:,None]
            cp=delta[...,None]
            H=(C@cp).squeeze(-1)
            val=np.sum((c+(C@cur[...,None]).squeeze(-1))*delta);slope=np.sum(delta*H)
            last=lambda m:np.r_[J[-1,:NX]@m[-1],m[-1,NX:]]
            a=last(delta);b=last(cur);val+=a@(pterm[1]+pterm[0]@b);slope+=a@(pterm[0]@a)
            u=q[:,NX:]+cur[:,NX:];v=du(q+cur,start);dd=du(delta,np.zeros(ND));dc=delta[:,NX:]
            lo=0.;hi=1.
            for k in range(10):
                m=.5*(lo+hi);us=u+dc*m;vs=v+dd*m
                der=val+m*slope+np.sum((us-np.clip(us,A.e.lo+.00004,A.e.hi-.00004))*dc)*(.68/sd)**2+np.sum((vs-np.clip(vs,-rate,rate))*dd)/sd**2
                if der>0:hi=m
                else:lo=m
            return hi
        cur=np.zeros_like(q)
        for j in range(inner):
            C[:,NX+b0,NX+b0]+=uw;c[:,NX:]+=ur
            p,last=ric(J,C,c,diff,vw,vr,pterm,initerr)
            C[:,NX+b0,NX+b0]-=uw;c[:,NX:]-=ur
            a=line(cur,p-cur);cur=cur+a*(p-cur)
            if a==1.:break
            _,uw,ur,vw,vr=boxes(q,start,A,rate,sd,cur)
        best=None
        for s in [1.,.62,.33,.14,.055,.018]:
            trial=q+s*cur
            xx,yy=A.derive(trial,False)
            parts=value(trial,xx,yy)
            val=parts.sum()
            if best is None or val<best[0]:best=(val,trial,s,parts)
            if val<.97*score.sum():break
        costs.append([i,time.perf_counter()-begin,*score,reg,best[2],*diagnosis(q,x,y,l,start,goal)])
        if i%3==0 or i==itr-1:
            print(i,round(time.perf_counter()-begin,2),*np.round(score,2),round(reg,4),best[2],*costs[-1][8:],flush=True)
            np.savez(tag+str(i)+'.npz',q=q,ref=ref,l=l,start=start,goal=goal,history=costs,calls=A.calls)
        if best[0]<score.sum()*1.0000001:
            reg=np.clip(reg*(.76 if best[2]>.6 else 1.25 if best[2]<.2 else 1.),.009,60.)
            q=best[1]
        else:reg=min(60.,reg*1.95)
    return q
if __name__=='__main__':
    tag,mode,base,jobs,iters=sys.argv[1:6]
    A=Linear(os.getenv('INIT','models/Bud.npz'),jobs=int(jobs))
    opt=json.loads(os.getenv('OPTS','{}'))
    if base=='new':
        q,l,start,goal=initial(A,mode=mode,wp=os.getenv('TARGET','tmp/pair35.npz'));ref=q.copy()
    else:
        d=np.load(base);q,l,start,goal,ref=(d[k] for k in ('q','l','start','goal','ref'))
    print(mode,base,len(q),opt)
    solve(A,q,l,start,goal,ref,tag='tmp/'+tag,itr=int(iters),**opt)

