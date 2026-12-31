"""Additional training-only high-frequency posture and turn network. Never modifies the original Gale bundle."""
from startlab import *
ACT2='actorShelter'
SP=DIR/'start.npz'
NN=4*44
def make_net():
    body=(D/'actorScull.c').read_text(encoding='utf8')
    frag='''        actone(m,d,&st->p,b,P,old,cmd,o,y,dest,st->target,st->ref);'''
    line=frag.strip()
    assert body.count(line)==1
    offset='NEWVEC+3200+64*8*44+71*CENTRES*UNIT+3*CENTRES*44+960+5*64*8*44'
    assert body.count(offset)==1
    body=body.replace(offset+',MW',offset+'+4*44,MW')
    extra='''
    // New standing reflex. One affine proprioceptive output layer feeds the actuator limiter on release from rest.
    if(!st->ticks){
        const float*leaf=old+'''+str(31037201+WIDTH*5)+''';
        double want[44];
        for(int j=0;j<44;j++){
            double local=d->qpos[j+7]-b->idle[j];
            double arm=d->qpos[7+(j>=37 || (21<=j && j<30)?23:14)]-b->idle[j>=37 || (21<=j && j<30)?23:14];
            double value=leaf[j]+local*leaf[44+j]+arm*leaf[88+j]+leaf[132+j]*(st->target[j]-b->idle[j]);
            want[j]=st->target[j]+value;
        }
        control(b,d->ctrl,want,st->target);
    }
'''
    body=body.replace(line,line+extra)
    create(body,ACT2)
    with np.load(WP) as d:
        save(SP,np.r_[d['w'],np.zeros(NN,'f')],d['P'])
def load(jobs):
    src=(D/'doubleactorShelter.c').read_text(encoding='utf8')
    evalname='sheltereval'
    text=src.replace('separation(m,d),pth','min2(mj_geomDistance(m,d,12,18,.12,NULL),mj_geomDistance(m,d,16,26,.12,NULL)),pth')
    assert src!=text
    if not (D/(evalname+'.c')).exists():(D/(evalname+'.c')).write_text(text)
    A=Dual(SP,ACT2,jobs=jobs)
    A.lib=ct.CDLL(str(build(evalname)))
    return A
def postresult(y):
    if len(y)==0:return np.array([-100.,-100.,20.,20.,20.])
    return np.array([1000*y[1:,18].min(),1000*y[1,18],y[:,10:14].max(),y[:,19].max()*1000,y[:,32].max()])
def screen():
    A=load(3);B=prepare(A)[:12]
    base=A.w[-NN:]
    cols=[0,3,6,9,*range(12,21),*range(30,37)]
    for col in [-1,*cols]:
        for a in ([0.]if col==-1 else [.049,-.049]):
            base[:]=0.;base[col]=a
            if col>=12:base[col+(9 if col<30 else 7)]=a
            z=np.stack(list(A.pool.map(lambda u:postresult(A.run(u,n=32)),B)))
            print(col,round(a,4),'gap5avg',round(z[:,1].mean(),5),'min5',round(z[:,1].min(),5),'min',round(z[:,0].min(),4),'avg',round(z[:,0].mean(),3),'slip',round(z[:,2].max(),3),flush=True)
    dump(DIR/'posture0.json',dict(calls=A.steps,cpu=A.cost))
if __name__=='__main__':
    if 'make'in sys.argv:make_net()
    if 'screen'in sys.argv:screen()


