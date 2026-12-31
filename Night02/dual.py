from tunehead import *
class Dual(Arena):
    def __init__(self,wp,actor='actorLake',jobs=12):
        super().__init__(wp,actor,jobs)
        self.lib=ct.CDLL(str(build('double'+actor)))
    def run(self,r,w=None,n=1500,mode=1,stopid=-100,keep=False,P=None):
        a=time.perf_counter()
        src,state,c,s=r
        if w is None:w=self.w
        if P is None:P=self.P
        if keep:d=mj.MjData(self.m)
        else:
            if not hasattr(self.local,'d'):self.local.d=mj.MjData(self.m)
            d=self.local.d
        if not hasattr(self.local,'tmp'):self.local.tmp=mj.MjData(self.m)
        st=np.empty_like(state)
        n=int(min(n,4*len(c)))
        rows=np.zeros((n,40)) if mode else None
        t=self.lib.advdual(*map(addr,[self.m,d,src,st,state,self.b,P,w,c,n,rows,mode,int(stopid),self.local.tmp]))
        with self.lock:self.steps+=abs(t);self.n+=1;self.cost+=time.perf_counter()-a
        if keep:
            if t<0 or t%4 or (stopid!=-100 and t==n):raise ValueError((s['uid'],t,n,stopid))
            return (d,st,c[t//4:],s),rows[:t] if mode else None
        return rows[:t if t>=0 else -t-1] if mode else t
def bad(A,ids,B,n):
    vals=list(A.pool.map(lambda r:A.run(r,n=n),B))
    for y in vals[:ids]:
        a=np.where(y[:,10:14].max(1)>.225)[0]
        print(len(y),[(int(t),int(y[t,0]),round(float(y[t,10:14].max()),4),int(y[t,33]),int(y[t,34])) for t in a[:20]])
    print('passed slip',sum(y[:,10:14].max()<.25 for y in vals),len(vals))
    return vals
if __name__=='__main__':
    A=Dual(sys.argv[1],os.getenv('ACTOR','actorLake'),int(os.getenv('JOBS',10)))
    B=A.bank(int(sys.argv[3]),stopid=int(sys.argv[2]))
    bad(A,2,B,int(sys.argv[4]))

