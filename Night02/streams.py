from assemble import *
def loadpart(file):
    d=np.load(file)
    return tuple(d[k] for k in ('q','l','start','goal'))
def writehead(w,P,k,readout,leader,width):
    a=BASE+k*32*UNIT
    m=readout.transpose(0,2,1).reshape(-1)
    w[a:a+len(m)]=m
    P[64+k]=leader;P[160+k]=width
def fused(name,run='tmp/pair35.npz',walk='tmp/fw35.npz',mid='tmp/mw2_18.npz',up='tmp/upC9.npz',down='tmp/fall21.npz',middle='tmp/md27.npz',slow='tmp/sl21.npz',jobs=8,kw={},prior='models/Bud.npz',dest='models',actor='actorRiver'):
    A=Linear(jobs=jobs)
    template=np.load(prior);w=np.zeros(BASE+80*32*UNIT,'f');P=np.zeros(264)
    w[:BASE]=template['w'][:BASE];P[:61]=template['P'][:61]
    wp=D/dest/(name+'.npz')
    pterm={}
    for title,f,k in [('run',run,43),('walk',walk,49),('mid',mid,56)]:
        if not f:continue
        q=np.load(f)['q'];x,y,J=A.derive(q)
        cfg=dict(rate=.004,flat=.57,boost=2.);cfg.update(kw.get(title,{}))
        width=cfg.pop('width',.8)
        K,p0=kal(q,J,y,**cfg)
        W=fit(q,K,radial(len(q),64,width=width))
        writehead(w,P,k,W,1,width)
        pterm[title,1]=p0
        _,pterm[title,-1]=kal(np.roll(q,len(q)//2,axis=0),np.roll(J,len(q)//2,axis=0),np.roll(y,len(q)//2,axis=0),**cfg)
    pterm['slow',1]=pterm['slow',-1]=np.diag(1./np.r_[.001,.003,.004,.003,np.full(44,.008),np.full(3,.02),np.full(3,.07),np.full(44,.17),np.full(44,.009)]**2)
    for title,f,nextmode in [('up',up,'run'),('down',down,'walk'),('middle',middle,'mid'),('slow',slow,'slow')]:
        if not f:continue
        q,l,start,goal=loadpart(f)
        x,y,J=A.derive(q)
        cfg=kw.get(title,{}).copy();width=cfg.get('width',.88)
        units,K=learn(A,q,l,start,J,y,pterm[nextmode,-int(l[-1,1])],knots=32,**cfg)
        for u,(a,b) in zip(units,segments(l)):writehead(w,P,int(l[a,0]),u,l[a,1],width)
    save(wp,w,P);dump(wp.with_suffix('.json'),dict(name=name,run=run,walk=walk,mid=mid,up=up,down=down,middle=middle,slow=slow,kw=kw,prior=prior,calls=A.calls,wallSim=A.work,actor=actor,sha=sha(wp)))
    return wp
def brief_all(A,count=24,base=0,n=6500,group='Practice',stopid=1,**kw):
    B=A.bank(count,group=group,stopid=stopid,base=base,**kw)
    ys=list(A.pool.map(lambda r:A.run(r,n=n),B))
    print('lengths',Counter(map(len,ys)))
    fails=Counter();per=Counter()
    for i,y in enumerate(ys):
        ends=blocks(y);q=sig(y,len(ends));pat=[];bad=[]
        for j,(a,b) in enumerate(ends):
            if b-a<44 or a>4800:continue
            k=int(q[j,10])
            if fail2(q[j]):bad.append((j,k,round(q[j,0].item(),3)));fails[k]+=1
            if i==0:pat.append((int(a),k))
        per.update([tuple(k for j,k,v in bad)])
        if i<4:print(i,len(y),bad)
    print('fails',fails,'patterns',per.most_common(4),'steps',A.steps)
    return ys
if __name__=='__main__':
    tag=sys.argv[1];cfg=json.loads(os.getenv('CONF','{}'))
    wp=fused(tag,**cfg) if len(sys.argv)<3 else D/'models'/(tag+'.npz')
    A=Arena(wp,'actorRiver',jobs=9)
    ys=brief_all(A,count=int(os.getenv('COUNT',16)),stopid=int(os.getenv('STOP',1)))
    np.save('tmp/'+tag+'trace.npy',ys[0])

