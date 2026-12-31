"""Offline learning of phase-gated linear neural experts. No teacher samples are loaded at deployment."""
from lin2 import *
from scipy.linalg import solve as sol
def resp(J):
    # State is measured configuration, rates and last issued command. Input is absolute next command.
    n=len(J);M=np.zeros((n,NX+NU,ND))
    M[:,:NX]=J[:,:NX];M[:,NX:,NX:]=np.eye(NU)
    return M
def kal(q,J,y=None,periodic=True,pterm=None,sr=.004,act=.021,rate=.003,boost=2.0,flat=.55,prec=1.,rt=0.,loops=4):
    n=len(J);jac=resp(J)
    if not periodic:assert pterm is not None
    # angular error, joint rates, velocity, height and attitude
    std=np.r_[.003,.005,.006,.005,np.full(44,.015),.045,.05,.045,np.full(3,.125),np.full(44,.30)]
    std[4:7]=.010;std[34:48]=.009;std[54+30:54+44]=.19
    d=np.tile((std/prec)**-2,(n,1))
    C=np.zeros((n,ND,ND))
    ii=np.arange(NX);C[:,ii,ii]=d
    C[:,NX:,NX:]=np.eye(NU)/act**2
    if y is not None and flat:
        penalty=np.zeros((n,NY))
        penalty[:,30:34]=np.where(y[:,30:34]>.13,flat/.032,0)
        penalty[:,:12]=np.where(abs(y[:,:12])<.0015,flat/.00044,0)
        penalty[:,18:21]=flat/.036
        penalty[:,24]=flat/.012
        penalty[:,28:30]=flat/.35
        yy=J[:,NX:,:]*penalty[:,:,None]
        C+=yy.transpose(0,2,1)@yy
    u=q[:,NX:];delta=np.diff(np.vstack([mu(u[-1]) if rt==1 else u[-1],u]),axis=0)
    R=(1.+boost*np.maximum(0,(np.abs(delta)-.010)/.0025)**2)/rate**2
    idx=np.arange(NU)
    P=np.zeros((ND,ND)) if pterm is None else pterm.copy()
    Ks=np.zeros((n,NU,ND))
    for itr in range(loops if periodic else 1):
        for t in range(n-1,-1,-1):
            Z=jac[t]
            hess=C[t]+Z.T@P@Z
            D=hess[NX:,NX:].copy();D[idx,idx]+=R[t]
            F=np.zeros((NU,ND));F[:,:NX]=hess[NX:,:NX];F[idx,NX+idx]=-R[t]
            K=sol(D,-F,assume_a='pos',check_finite=False)
            P=F.T@K
            P[:NX,:NX]+=hess[:NX,:NX]
            P[NX+idx,NX+idx]+=R[t]
            P=(P+P.T)*.5
            Ks[t]=K
        if rt==1:P=M.T@P@M
    return Ks,P
def radial(n=104,m=32,phase=0.,width=.80,cyclic=True):
    pos=(np.arange(n)/n)*m+phase
    centers=np.arange(m)
    delta=(pos[:,None]-centers)
    if cyclic:delta=(delta+m/2)%m-m/2
    val=np.exp(-(delta/width)**2)
    return val/val.sum(1,keepdims=True)
def design(q,prev=None):
    if prev is None:prev=q[-1,NX:]
    X=np.ones((len(q),ND+1))
    X[:,:NX]=q[:,:NX]
    X[:,NX:ND]=np.vstack([prev,q[:-1,NX:]])
    return X
def fit(q,K,F,prev=None,reg=2.e-6,mag=1.,track=1.e-11,method=1):
    # First fit mean feedback, then closest state feedback satisfying self-supervision.
    n,m=F.shape
    X=design(q,prev);targets=q[:,NX:]
    w=np.empty((m,NU,ND+1))
    emp=sol(F.T@F+reg*np.eye(m),F.T,assume_a='pos',check_finite=False)
    w[:,:,:ND]=(emp@K.reshape(n,-1)).reshape(m,NU,ND)
    if method==0:w[:,:,-1]=emp@(targets-np.einsum('tij,tj->ti',K,X[:,:ND]))
    else:
        pred=(F@w[:,:,:ND].reshape(m,-1)).reshape(n,NU,ND)
        w[:,:,-1]=emp@(targets-np.einsum('tij,tj->ti',pred,X[:,:ND]))
    G=(F@w.reshape(m,-1)).reshape(n,NU,ND+1)
    residual=targets-np.einsum('tij,tj->ti',G,X)
    scale=np.r_[.5,np.full(3,1.),np.full(44,1.),np.full(6,.085),np.full(44,.053),np.full(44,1.),mag]
    Z=(F[:,:,None]*(X*scale)[:,None,:]).reshape(n,-1)
    # Low-rank projection of the readout. No time-indexed action file in the fit.
    dw=Z.T@sol(Z@Z.T+np.eye(n)*track,residual,assume_a='pos',check_finite=False)
    w+=dw.reshape(m,-1,NU).transpose(0,2,1)*scale
    return np.ascontiguousarray(w)
def network(W,F):
    return (F@W.reshape(len(W),-1)).reshape(len(F),NU,ND+1)
def spectral(J,K,rt=0):
    jac=resp(J)
    T=np.eye(ND);L=jac[:,:,:NX].copy()
    for Z,k in zip(jac,K):
        coeff=Z[:,NX:]@k[:,:ND];coeff[:,:NX]+=Z[:,:NX]
        T=coeff@T
    if rt:T=M@T
    return np.sort(abs(np.linalg.eigvals(T)))[-5:]
def simulate(A,q,gain,nperiod=8,dx=None,prev=None,physical=True):
    d=mj.MjData(A.m)
    x=q[0,:NX].copy()
    if dx is not None:x+=dx
    d.qpos[1]=x[0];d.qpos[3]=np.sqrt(1.-np.sum(x[1:4]**2));d.qpos[4:]=x[1:48];d.qvel[:]=x[48:]
    d.ctrl[:]=q[-1,NX:] if prev is None else prev
    n=len(q);seq=np.zeros((nperiod*n,ND))
    obs=np.ones(ND+1)
    from common import exact_control
    for t in range(len(seq)):
        j=t%n
        obs[0]=d.qpos[1];obs[1:48]=d.qpos[4:];obs[48:NX]=d.qvel;obs[NX:ND]=d.ctrl
        des=gain[j]@obs
        u=d.ctrl+np.clip(des-d.ctrl,-.01249999,.01249999)
        d.ctrl[:]=exact_control(A.e,d.ctrl,u)
        seq[t,:NX]=obs[:NX];seq[t,NX:]=d.ctrl
        mj.mj_step(A.m,d)
        if d.qpos[1]<.55 or d.xmat[1,4]<.906 or d.xmat[3,4]<.906:break
    A.steps+=t+1
    return seq[:t+1]
def errors(A,q,t):
    n=len(q);xx,y=A.derive(t,False)
    err=t-q[np.arange(len(t))%n]
    return np.round([len(t),np.max(abs(err[:,:48])),np.max(abs(err[-n:,:48])),np.max(abs(err[-n:,NX:])),y[:,30:34].max(),y[-n:,30:34].max(),np.mean(y[:,20]),y[:,28:30].max(),y[:,:12].min()*1000,np.min(y[:,26])*1000],5)
def test():
    A=Linear(jobs=10);d=np.load(sys.argv[1]);q=d['q']
    x,y,J=A.derive(q)
    for rate,flat,boost in [(.004,.57,2.),(.007,.88,2.),(.003,.27,7.),(.009,1.1,4.)]:
        K,P=kal(q,J,y,rate=rate,flat=flat,boost=boost)
        print('rate',rate,flat,boost,'base',spectral(J,K)[-1],flush=True)
        for m in [16,24,32,40,48]:
            F=radial(len(q),m)
            W=fit(q,K,F)
            G=network(W,F)
            s=spectral(J,G)[-1]
            t=simulate(A,q,G,nperiod=8)
            print(m,'radius',round(s,4),'max',round(abs(W).max(),3),*errors(A,q,t),flush=True)
if __name__=='__main__':test()


