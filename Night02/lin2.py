from signal_lib import *
NX,NU,NY=98,44,104
ND=NX+NU
IO=NX+NY
def matflip(order,sign):
    M=np.eye(len(order))[order]*np.array(sign)[:,None]
    assert np.all(M@M==np.eye(len(M)))
    return M
UI=np.r_[0:12,21:30,12:21,37:44,30:37]
US=np.r_[np.tile([1.,-1.,-1.],4),np.ones(32)]
XI=np.r_[0:4,4+UI,48:54,54+UI]
XS=np.r_[1.,1.,-1.,-1.,US,-1.,1.,1.,1.,-1.,-1.,US]
MI=np.r_[XI,NX+UI]
MS=np.r_[XS,US]
M=matflip(MI,MS)
MX=M[:NX,:NX]
MU=M[NX:,NX:]
def mirror(q):return q[...,MI]*MS
def mx(x):return x[...,XI]*XS
def mu(u):return u[...,UI]*US
class Linear(Arena):
    def __init__(self,wp='models/Bud.npz',jobs=12):
        super().__init__(wp,'actorSpring',jobs)
        self.jac=ct.CDLL(str(build('mapcorn')))
        self.calls=0;self.work=0
        self.idle=self.e.native.idle_ctrl.copy()
    def traj(self,r,n):
        src,state,c,s=r
        d=mj.MjData(self.m);self.lib_copy(d,src);st=state.copy()
        q=np.zeros((n+1,ND));lab=np.empty((n,6))
        assert n<=len(c)*4
        self.jac.teacher(*map(addr,[self.m,d,st,self.b,self.P,self.w,c,n,q,lab]))
        self.steps+=n
        return q,lab
    def derive(self,q,jac=True):
        t=time.perf_counter()
        q=np.ascontiguousarray(q,dtype='d')
        assert q.ndim==2 and q.shape[1]==ND and np.isfinite(q).all()
        n=len(q);z=np.empty((n,IO));mat=np.empty((n,ND,IO)) if jac else None
        def part(ab):
            a,b=ab
            if not hasattr(self.local,'d'):self.local.d=mj.MjData(self.m)
            self.jac.derive(*map(addr,[self.m,self.local.d,q[a:],int(b-a),int(jac),z[a:],mat[a:] if jac else None]))
        k=max(1,n//(self.pool._max_workers*4))
        if not jac and n<=100:part((0,n))
        else:list(self.pool.map(part,[(a,min(n,a+k)) for a in range(0,n,k)]))
        self.calls+=n*(1+jac*ND);self.work+=time.perf_counter()-t
        if not jac:return z[:,:NX],z[:,NX:]
        return z[:,:NX],z[:,NX:],np.ascontiguousarray(mat.transpose(0,2,1))
    def baseline(self,index=0,sign=1,n=52*22,stopid=43,**kw):
        r=self.prefix(index,sign,stopid=stopid,**kw)
        return self.traj(r,n)
if __name__=='__main__':
    A=Linear(jobs=8);q,lab=A.baseline()
    x,y=A.derive(q[:-1],False)
    print('diff',abs(x-q[1:,:NX]).max(),abs(x-q[1:,:NX]).mean())
    mm=mirror(q)
    xm,ym=A.derive(mm[:-1],False)
    print('sym diff',abs(xm-mx(x)).max(),abs(y[:,18]+ym[:,18]).max(),abs(y[:,20]-ym[:,20]).max())
    z=abs(q[:-53]-mm[52:-1]).reshape(-1,52,ND)
    print('cycle rms qpos, qvel, u x1000')
    print(np.round(np.stack([np.sqrt((z[:,:,a:b]**2).mean((1,2))) for a,b in [(0,48),(48,98),(98,142)]],1)*1e3,3))
    j=np.argmin(np.mean(z*z,(1,2)))*52
    t=time.perf_counter();x,y,J=A.derive(q[j:j+52]);print('derive',j,time.perf_counter()-t,np.max(abs(J)),np.round([y[:,20].mean(),y[:,30:34].max(),y[:,28:30].max(),y[:,26].min(),y[:,:12].min(),y[:,0:6].min(1).max(),y[:,6:12].min(1).max()],4))
    print('hip',q[j,:4],lab[j]);print('rank',np.linalg.cond(np.eye(98)-MX@np.linalg.multi_dot(list(J[::-1,:98,:98]))))

