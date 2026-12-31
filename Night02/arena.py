from common import *
from deploy import box
from tracks import make
from build import build
import concurrent.futures as cf,ctypes as ct,threading
WIND=json.loads((D/'release.json').read_bytes())['Wind']
def addr(x):
    if type(x) in (int,type(None)):return x
    if hasattr(x,'_address'):return ct.c_void_p(x._address)
    assert isinstance(x,np.ndarray) and x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def save(file,w,p,**extra):
    file=pathlib.Path(file)
    with file.with_suffix('.part').open('wb') as f:np.savez(f,w=w,P=p,**extra)
    os.replace(file.with_suffix('.part'),file)
def guard(stop=True):
    if time.time()>END-480 and stop:return False
    if not (D/'logs/guard.jsonl').exists() or (D/'watch.stop').exists():return True
    while True:
        with open('logs/guard.jsonl','rb') as f:
            f.seek(max(0,os.path.getsize(f.name)-2048))
            a=json.loads(f.readlines()[-1])
        if a['action']=='normal' and time.time()-a['utc']<30:return True
        if a['action']=='throttle':time.sleep(.75);return True
        if time.time()>END-480 and stop:return False
        if time.time()-a['utc']>65:return False
        time.sleep(3)
class Arena:
    def __init__(self,wp='models/Zero.npz',actor='actorFlex',jobs=12):
        self.e=world();self.m=self.e.model;self.b=box(self.e);self.actor=actor
        self.lib=ct.CDLL(str(build('train'+actor)))
        self.size=self.lib.msize(0)
        with np.load(wp) as f:self.P=f['P'].copy();self.w=f['w'].copy()
        assert self.w.shape==(self.lib.msize(7),) and self.w.dtype==np.float32
        self.pool=cf.ThreadPoolExecutor(jobs);self.local=threading.local()
        self.lock=threading.RLock()
        self.steps=0;self.n=0;self.cost=0.
    def root(self,i,side=1,group='Practice',task='joint',**kw):
        assert group in ['Practice','Design','Memory','MemDev']
        s,c=make(group,i,side,**{**WIND[task],**kw})
        d=mj.MjData(self.m);st=np.zeros(self.size,'u1')
        with self.lock:
            self.e.reset(dict(seed=groups[group][s['root']]))
            self.lib_copy(d,self.e.data)
        self.lib.start_micro(addr(st),int(side))
        return d,st,c,s
    def lib_copy(self,d,src):
        mj.mj_copyData(d,self.m,src)
    def run(self,r,w=None,n=1500,mode=1,stopid=-100,keep=False,P=None):
        a=time.perf_counter()
        src,state,c,s=r
        if w is None:w=self.w
        if P is None:P=self.P
        if keep:d=mj.MjData(self.m)
        else:
            if not hasattr(self.local,'d'):self.local.d=mj.MjData(self.m)
            d=self.local.d
        st=np.empty_like(state)
        n=int(min(n,4*len(c)))
        rows=np.zeros((n,40)) if mode else None
        t=self.lib.advance(*map(addr,[self.m,d,src,st,state,self.b,P,w,c,n,rows,mode,int(stopid)]))
        with self.lock:self.steps+=abs(t);self.n+=1;self.cost+=time.perf_counter()-a
        if keep:
            if t<0 or t%4 or (stopid!=-100 and t==n):raise ValueError((s['uid'],t,n,stopid))
            return (d,st,c[t//4:],s),rows[:t] if mode else None
        return rows[:t if t>=0 else -t-1] if mode else t
    def prefix(self,i,side=1,group='Practice',stopid=1,**kw):
        return self.run(self.root(i,side,group,**kw),n=12000,mode=0,stopid=stopid,keep=True)[0]
    def bank(self,count=8,group='Practice',stopid=1,base=0,**kw):
        return list(self.pool.map(lambda i:self.prefix(i//2,1-2*(i%2),group,stopid,**kw),range(base,base+count)))
def blocks(y):
    t=np.r_[0,np.flatnonzero(np.diff(y[:,37]))+1,len(y)]
    return list(zip(t[:-1],t[1:]))
def show(y):
    print(' id   t   len   v0     v1   vel    slip at  gm   N   vz    vy     h  lift  BW   pen  gap  air  kneeROM  yaw')
    for t,u in blocks(y):
        q=y[t:u];k=int(q[0,2]);a=int(q[0,0])
        slip=q[:,10:14].max(1);j=slip.argmax()
        off=np.flatnonzero(q[:,8+k]<5)
        start=t+(off[0] if len(off) else 0)
        lift=1000*(q[:,16+k].max()-y[max(0,start-15),16+k])
        print('%3d %4d %3d %.3f %.3f %.3f  %.3f %2d %2d %4.0f %+5.2f %+5.2f %4.1f %4.1f %.2f %4.1f %4.1f %2d %5.1f %5.2f'%(a,t,u-t,*q[0,3:5],q[:,5].mean(),slip[j],j,q[j,33],q[j,34],q[j,35],q[j,36],q[:,14+k].max()*1000,lift,q[:,8:10].sum(1).max()/441.405855,q[:,19].max()*1000,q[:,18].min()*1000,((q[:,8:10].max(1)<1)&(q[:,14:16].min(1)>.001)).sum(),np.degrees(np.ptp(y[t:min(u+52,len(y)),20+k])),np.degrees(q[:,24].mean())))
if __name__=='__main__':
    A=Arena(*sys.argv[1:3]);t=time.perf_counter()
    B=A.bank(12);print('bank',A.steps,time.perf_counter()-t)
    t=time.perf_counter();ys=list(A.pool.map(lambda i:A.run(B[i%12],n=3850),range(48)))
    print('roll',sum(map(len,ys)),time.perf_counter()-t)
    show(ys[0])
    for y in ys[:12]:print(len(y),[int(y[t,0]) for t,u in blocks(y) if y[t,0]!=43])

