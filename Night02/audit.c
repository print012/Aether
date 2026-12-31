// Post-evaluation audit only. No policy or prior measurement code is linked into this verifier.
// Reset is in Python. Read archived servo output only, integrate and check two contact clocks.
#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
static inline double hi(double a,double b){return a>b?a:b;}
static double tang(const double *jac,const double *qdot,const double *axis) {
    double v[3]={0.,0.,0.};
    for (int k=0;k<3;k++) for (int j=0;j<50;j++) v[k]+=jac[50*k+j]*qdot[j];
    // Magnitude of v cross the contact normal, independent of tangential basis.
    double a=v[1]*axis[2]-v[2]*axis[1],b=v[2]*axis[0]-v[0]*axis[2],c=v[0]*axis[1]-v[1]*axis[0];
    return sqrt(a*a+b*b+c*c);
}
static int check(const mjModel*m,mjData*d,const double *vpre,const double*st,int j,int clock,double*summary) {
    double total[2]={0.,0.},peak[2]={0.,0.};
    int invalid=0,walls=0;
    for(int h=0;h<d->ncon;h++) {
        const mjContact*pt=d->contact+h;
        int u=pt->geom[0],v=pt->geom[1];
        walls+=(u>0 && u<5)||(v>0 && v<5);
        if(u&&v)continue;
        int g=u?u:v;
        int body=m->geom_bodyid[g];
        if(body!=16&&body!=17&&body!=20&&body!=21){invalid+=pt->dist<0;continue;}
        int side=body>=20;
        double f[6];mj_contactForce(m,d,h,f);
        if(f[0]>0)total[side]+=f[0];
        if(f[0]<5.)continue;
        double J[150];
        mj_jac(m,d,J,NULL,pt->pos,body);
        double slip=tang(J,d->qvel,pt->frame);
        peak[side]=hi(peak[side],slip);
        summary[clock]++;
        if(!clock){
            double old=tang(J,vpre,pt->frame);
            summary[8+2*j+side]=hi(summary[8+2*j+side],old);if(old>summary[2]){summary[2]=old;summary[3]=j;}
            if(old>=.25)summary[4]++;
        }
    }
    for(int i=0;i<2;i++) {
        summary[5]=hi(summary[5],fabs(total[i]-st[i]));
        summary[6]=hi(summary[6],fabs(peak[i]-st[2+i]));
    }
    if(total[0]+total[1]>summary[7])summary[7]=total[0]+total[1];
    return invalid!=(int)st[4]||walls!=(int)st[5];
}
__declspec(dllexport) int certify(const mjModel*m,mjData*d,mjData*tmp,const double *record,int n,double *result) {
    if(m->nq!=51||m->nv!=50||m->nu!=44||m->opt.timestep!=.005||m->na||d->time!=0)return -1;
    for(int i=0;i<n;i++) {
        const double*x=record+272*i;
        double velocity[50];memcpy(velocity,d->qvel,sizeof(velocity));
        memcpy(d->ctrl,x+181,44*sizeof(double));
        mj_step(m,d);
        if(memcmp(d->qpos,x+80,51*8)||memcmp(d->qvel,x+131,50*8)||memcmp(d->actuator_force,x+225,44*8)||d->time!=x[18])return 10000000+i;
        for(int k=0;k<m->nbody*6;k++)if(d->xfrc_applied[k]!=0.)return 20000000+i;
        for(int k=0;k<50;k++)if(d->qfrc_applied[k]!=0.)return 30000000+i;
        if(check(m,d,velocity,x,i,0,result))return 40000000+i;
        // Only the post-integration state and actual command can produce the second clock.
        memcpy(tmp->qpos,d->qpos,51*8);memcpy(tmp->qvel,d->qvel,50*8);
        memcpy(tmp->qacc_warmstart,d->qacc_warmstart,50*8);memcpy(tmp->ctrl,d->ctrl,44*8);
        tmp->time=d->time;
        mj_forward(m,tmp);mj_subtreeVel(m,tmp);
        if(check(m,tmp,NULL,x+8,i,1,result))return 50000000+i;
        if(memcmp(tmp->subtree_com+3,x+20,3*8)||memcmp(tmp->subtree_linvel+3,x+23,3*8))return 60000000+i;
        if(result[5]>1e-8||result[6]>1e-10)return 70000000+i;
        if(memcmp(d->ctrl,x+181,44*8)||x[19]!=0.)return 80000000+i;
    }
    return 0;
}

