from arena import *
# Positive lateral axis +X is left, forward +Z. Measured support positions use the last integrated contact clock.
def heading(a):return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
def actual(s,sign):
    k=12+(0 if sign==1 else 2)
    return s[k:k+2]
def wrap_angle(a):return (a+np.pi)%(2*np.pi)-np.pi
def observation(s):
    sign=-int(s[0]);b=heading(s[4]);st=actual(s,-sign)
    fv=lambda v:(b.T@v)*[sign,1.]
    return np.r_[s[7],s[5],s[8]*sign,s[9]*sign,s[10],s[11]*sign,
                 fv(s[16:18]-st),fv(s[22:24]),s[18],wrap_angle(s[19]-s[4])*sign,s[20]*sign,s[21],s[24]*sign,
                 s[25+int(sign==1)]/441.,wrap_angle(s[27+int(sign==1)]-s[4])*sign,fv(actual(s,sign)-st),fv(s[29:31]-st)]
def local(s,point):
    sign=-int(s[0])
    return (heading(s[4]).T@(point-actual(s,-sign)))*[sign,1.]
def target(s,t):
    return local(s,actual(t,int(t[0])))
def cadence(v):
    return int(np.clip(np.floor(43.79-37*v),25,38))
def command(s,v,omega):
    # Invert the already frozen stepwise L2 filter, identically for all arms.
    v=np.clip(v,.195,.327)
    f=s[5];c=1.22 if v>=f else .7767277488428044
    u=f+(v-f)/(1.+.91*c)
    return np.array([u,np.clip(omega,-.399,.399)],'d')
class Feet(Arena):
    def __init__(self,wp='models/Light0.npz',actor='actorLight',jobs=10):
        super().__init__(wp,actor,jobs)
        self.lib=ct.CDLL(str(build('pulse'+actor)))
    def trial(self,group,i,leg,decision,practice=False,num=18,formal=False,rest=None,transfer=False):
        assert group in (['Growth','Transfer','Spots'] if formal else ['Memory','MemDev'])
        seed=groups[group][group+f'{i:03d}']
        tt=time.perf_counter();d=mj.MjData(self.m);st=np.zeros(self.size,'u1')
        with self.lock:
            self.e.reset(dict(seed=seed));self.lib_copy(d,self.e.data)
        self.lib.start_micro(addr(st),int(leg))
        uid=group+f'{i:03d}_'+('L' if leg>0 else 'R')
        out=[];cmd=[];events=[];failed=False;executed=0
        args=list(map(addr,[self.m,d,st,self.b,self.P,self.w]))
        def act(c,tag,n=0):
            nonlocal failed,executed
            c=np.asarray(c,dtype='d');b=np.empty(34)
            k=self.lib.pulse(*args,addr(c),n,addr(b));executed+=abs(k);failed=k<0
            if not failed:assert k%4==0 and (n or b[2]==b[3])
            size=(abs(k)+3)//4
            a=sum(map(len,cmd));cmd.append(np.tile(c,(size,1)))
            events.append(dict(tag=tag,start=a,end=a+size,speed=c[0],rate=c[1],ramp=False))
            out.append(b);return b
        if transfer:
            plan,c=make(group,i,leg,**WIND['joint'])
            finish=next(j+1 for j,e in enumerate(plan['events']) if e['tag']=='extend')
            prefix=plan['events'][:finish]
            pre_cmd=c[:prefix[-1]['end']];end=0
            # The preceding run and first U-turn are executed once, without any reset.
            for ev in prefix:
                if failed:break
                lo=ev['start'];hi=ev['end']
                if not ev['ramp']:s=act(pre_cmd[lo],ev['tag'],hi-lo)
                else:
                    for j0 in range(lo,hi):
                        s=act(pre_cmd[j0],ev['tag'],1)
                        if failed:break
            events=prefix.copy();cmd=[pre_cmd.copy()]
            if not failed:
                s=act([s[7],0.],'settle')
                for _ in range(2):
                    if failed:break
                    s=act(command(s,.244,0.),'approach')
        else:
            s=act([0.,0.],'rest',rest if rest is not None else 121+i%13)
            for step in range(8):
                if failed:break
                s=act([.222,0.] if step<5 else command(s,.244,0.),'approach')
        inp=[];markers=[];pre=[];post=[]
        if not failed:
            for j in range(num):
                u,g=decision(j,s)
                c=command(s,*u)
                inp.append(u);markers.append(g);pre.append(s)
                s=act(c,'mark');post.append(s)
                if failed:break
        for j in range(5):
            if failed:break
            s=act(command(s,.226,0.),'depart')
        if not failed:act([0.,0.],'stop',290)
        if failed:
            j0=sum(map(len,cmd))
            events.append(dict(tag='stop',start=j0,end=j0+290,speed=0.,rate=0.,ramp=False))
            cmd.append(np.zeros((290,2)))
        c=np.vstack(cmd);wall=time.perf_counter()-tt
        spec=dict(group=group,root=uid[:-2],uid=uid,first=leg,scenario='relayMarks' if transfer else 'marks',events=events,ticks=len(c),intentSHA=hashlib.sha256(c.tobytes()).hexdigest())
        with self.lock:self.n+=1;self.steps+=executed;self.cost+=wall
        return dict(spec=spec,cmd=c,obs=np.array(out),pre=np.array(pre),post=np.array(post),actions=np.array(inp),markers=np.array(markers),failed=failed,wall=wall,executed=executed)
def practice(i,n=28):
    rng=np.random.default_rng(685411+i)
    u=rng.uniform(.209,.311,size=n);w=rng.uniform(-.357,.357,size=n)
    # No supplied target motions. Explore paired tuning variables in the actual world.
    def decide(j,s):
        return np.array([u[j],w[j]]),[0.,0.]
    return decide
def make_xy(result):
    X=[];U=[]
    for s,t,a in zip(result['pre'],result['post'],result['actions']):
        X.append(np.r_[target(s,t),observation(s)])
        U.append([a[0],a[1]*-s[0]])
    return np.array(X),np.array(U)
if __name__=='__main__':
    A=Feet()
    r=A.trial('Memory',0,1,practice(0),num=24)
    x,u=make_xy(r)
    for s,t,p,v in zip(r['pre'],r['post'],x,u):
        print('%d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %d'%(t[1],*v,*p[:2],*p[2:6],t[7],t[25+int(t[0]<0)]))
    print(r['executed'],r['failed'],r['wall'])


