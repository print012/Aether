#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
// Non-adjacent limbs and axial skeleton. Adjacent links, clavicles and shoulder attachments are not gaps.
static int required(int i,int j){
    if(i<5||j<=i||i==10||i==14||j==10||j==14)return 0;
    if(i<10){
        if(j<10)return 0;
        if(i==7&&(j==11||j==15))return 0;
        if(i==5&&(j==18||j==26))return 0;
        return 1;
    }
    if(i>=18)return i<=25&&j>=26;
    if(j>=18)return 1;
    if(i>=11&&i<=13&&j>=15)return 1;
    if((i==11&&j==13)||(i==15&&j==17))return 1;
    return 0;
}
__declspec(dllexport) void all_dist(const mjModel*m,mjData*d,const double*q,int n,int stride,double*z,int*ij){
    for(int t=0;t<n;t++,q+=stride){
        memcpy(d->qpos,q,51*8);mj_fwdPosition(m,d);
        double lo=.025;int pair=0;
        for(int i=5;i<34;i++)for(int j=i+1;j<34;j++){
            if(!required(i,j))continue;
            double bound=m->geom_rbound[i]+m->geom_rbound[j]+fmax(0.,lo);
            double dist=0.;
            for(int k=0;k<3;k++){double x=d->geom_xpos[i*3+k]-d->geom_xpos[j*3+k];dist+=x*x;}
            if(dist>bound*bound)continue;
            double r=mj_geomDistance(m,d,i,j,.03,NULL);
            if(r<lo){lo=r;pair=100*i+j;}
        }
        z[t]=lo;ij[t]=pair;
    }
}

