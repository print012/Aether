from markcheck import *
def armfit(X,U,key):
    if key=='Damped':return None,dict(angular=.8)
    if key=='Dead':return None,dict(mode='dead')
    if key=='Geometry':return None,{}
    if key=='Local':
        X=X.copy();X[:,2:]=0
    if key=='Scramble':
        X=X.copy();X[:,2:]=np.random.default_rng(861029).permutation(X[:,2:],axis=0)
    n={'One':1,'Four':4}.get(key,len(X))
    return fit(X[:n*28],U[:n*28],order=2,ridge=.003),{}
def runpilot():
    A=Feet('models/Reserve/best.npz','actorAxis',jobs=5)
    rows,X,U=learn_data(A,16);print('practice',A.steps,A.cost)
    arms=['Damped','Local','Scramble','Full']
    def run(j):
        i,k=j
        f,cfg=armfit(X,U,k)
        r=A.trial('MemDev',i,1-2*(i%2),agent(task(i,'MemDev'),f,**cfg),num=16,transfer=True)
        return measure(r),r
    recs=list(A.pool.map(run,[(i,k) for k in arms for i in range(6)]))
    z=np.stack([v for v,r in recs]).reshape(len(arms),-1,6)
    print('transfer',A.steps,A.cost)
    for name,a in zip(arms,z):print(name,np.round(a.mean(0),3),np.round(a[:,1],2))
    for i in [-1,0]:
        _,r=recs[i];s=combine_spec(r)
        raw=execute(A.e,'models/Reserve/best.npz','actorAxis',s,r['cmd'])
        m=mixed(raw,s);g=assess_foot(r,raw,m);print(i,m['mixedFailures'],m['stepErrors'][:4],m['runOK'],g['hits'],g['max'],g['loaded'],m['minProg'],m['rollPeakMM'])
if __name__=='__main__':runpilot()

