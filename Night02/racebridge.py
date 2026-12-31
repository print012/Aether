from sections import *
from feedback import *
FAST=['pair35','swiftpair55','rampA49','speed1_49','speed2_51','high3_41']
SPEED=[1.822,1.855,1.901,1.954,2.013,2.052]
def readfast(j):return np.load('tmp/'+FAST[j]+'.npz')['q']
def segment(A,j,rev=False):
    i,k=(j,j-1) if rev else (j-1,j)
    p=readfast(i);r=readfast(k)
    start=np.r_[p[0,:NX],p[-1,NX:]]
    goal=np.r_[r[52,:NX],r[51,NX:]]
    alpha=np.linspace(.08,.93,52)[:,None]
    q=p[:52]+alpha*(r[:52]-p[:52])
    l=np.zeros((52,6));l[:,0]=11+j+(16 if rev else 0);l[:,1]=1.;l[:,2]=np.arange(52)/52;l[:,3]=SPEED[i];l[:,4]=SPEED[k];l[:,5]=13
    return q,l,start,goal,q.copy()
def trajectory(A,j,rev,tag,itr,opts):
    args=segment(A,j,rev)
    nm=tag+str(j)+('d' if rev else 'u')+'_'
    solve(A,*args,tag='tmp/'+nm,itr=itr,**opts)
if __name__=='__main__':
    tag,i,j,workers,itr=sys.argv[1:6]
    A=Linear(jobs=int(workers))
    opts=dict(endw=.77,rate=.01238,sd=.000185,reg=.22,inner=5,opts=dict(slip=.187,force=2.32,par=.00018,amp=.6,clear=.033))
    opts.update(json.loads(os.getenv('OPTS','{}')))
    for k in range(int(i),int(j)+1):
        for rev in (False,True):
            print(tag,k,rev,opts,flush=True)
            trajectory(A,k,rev,tag,int(itr),opts)

