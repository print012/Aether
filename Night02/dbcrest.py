from common import *
from build import build
def create(actor):
    s=(D/'rollcrest.c').read_text(encoding='utf-8-sig')
    body=s[s.index('API int advance('):].replace('API int advance(','API int advdual(').replace('int mode,int stopid)','int mode,int stopid,mjData*tmp)')
    body=body.replace('        if(d->qpos[1]<.55', '''        if(mode){
            tmp->time=d->time;
            memcpy(tmp->qpos,d->qpos,51*8);memcpy(tmp->qvel,d->qvel,50*8);
            memcpy(tmp->ctrl,d->ctrl,44*8);memcpy(tmp->qacc_warmstart,d->qacc_warmstart,50*8);
            mj_forward(m,tmp);
            double rr[NC];
            if(monitor_step(m,tmp,tmp->qvel,state,rr))return -t-1;
            double *out=rows+t*NC;
            if(max2(rr[10],rr[11])>max2(max2(out[10],out[11]),max2(out[12],out[13]))){
                for(int j=33;j<=36;j++)out[j]=rr[j];
            }
            for(int i=0;i<2;i++)out[10+i]=max2(out[10+i],rr[10+i]);
            out[32]=max2(out[32],rr[32]);out[19]=max2(out[19],rr[19]);
        }
        if(d->qpos[1]<.55''')
    r=(D/(actor+'.c')).read_text(encoding='utf-8-sig')+'\n'+s+'\n'+body
    (D/('double'+actor+'.c')).write_text(r)
    build('double'+actor)
if __name__=='__main__':create(sys.argv[1])

