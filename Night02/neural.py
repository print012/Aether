from dp import *
def learn(A,q,l,start,J,y,P,knots=16,width=.88,method=1,**kw):
    K,_=kal(q,J,y,periodic=False,pterm=P,**kw)
    units=[]
    for j,(a,b) in enumerate(segments(l)):
        F=radial(b-a,knots,width=width,cyclic=False,phase=0.)
        w=fit(q[a:b],K[a:b],F,prev=start[NX:] if not a else q[a-1,NX:],method=method)
        units.append(w)
    return np.stack(units),K
def unpack(units,l,width=.88):
    return np.vstack([network(w,radial(b-a,len(w),width=width,cyclic=False)) for w,(a,b) in zip(units,segments(l))])
def run_teacher(A,q,K,start):
    X=design(q,start[NX:])[:,:ND]
    return np.concatenate([K,(q[:,NX:]-(K@X[...,None])[:,:,0])[:,:,None]],axis=-1)
def steady(A,q,knots=32,width=.8,**kw):
    x,y,J=A.derive(q)
    K,P=kal(q,J,y,**kw)
    F=radial(len(q),knots,width=width)
    W=fit(q,K,F)
    return network(W,F),P,W
def local_test(A,q,l,start,goal,anchor,kw={},dims=[0,16],width=.88):
    x,y,J=A.derive(q)
    g0,P,W=steady(A,anchor,rate=.004,flat=.57,boost=2.)
    for n in dims:
        if not n:
            K,_=kal(q,J,y,periodic=False,pterm=P,**kw)
            G=run_teacher(A,q,K,start)
        else:
            units,K=learn(A,q,l,start,J,y,P,knots=n,width=width,**kw)
            G=unpack(units,l,width)
        allq=np.vstack([q,np.tile(anchor,(5,1))]);G=np.vstack([G,np.tile(g0,(5,1,1))])
        t=simulate(A,allq,G,nperiod=1,prev=start[NX:])
        if len(t)<len(q):
            print(n,'fell',len(t));continue
        x0,y0=A.derive(t,False)
        print(n,len(t),*diagnosis(t[:len(q)],x0[:len(q)],y0[:len(q)],l,start,goal),'race',np.round([y0[len(q):,30:34].max(initial=0),y0[-104:,30:34].max(),y0[-104:,20].mean(),np.max(abs(t[:len(q),:48]-q[:,:48])),y0[-104:,26].min()],4),flush=True)
        if n==0:
            print('transition',[(int(l[a,0]),round(float(y0[a:b,30:34].max()),3),round(float(np.max(abs(t[a:b,:48]-q[a:b,:48]))),4)) for a,b in segments(l)])
if __name__=='__main__':
    A=Linear(jobs=8)
    d=np.load(sys.argv[1]);q,l,start,goal=(d[k] for k in ('q','l','start','goal'))
    high=anchor(A,'tmp/pair35.npz',-l[-1,1])
    for rate,flat,boost in [(.004,.55,2.),(.007,.88,3.),(.003,.27,7.)]:
        local_test(A,q,l,start,goal,high,kw=dict(rate=rate,flat=flat,boost=boost))

