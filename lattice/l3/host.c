#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
__declspec(dllimport) int __stdcall QueryPerformanceCounter(int64_t*);
__declspec(dllimport) int __stdcall QueryPerformanceFrequency(int64_t*);
typedef void (*actor)(const mjModel*,mjData*,void*,const double*,const double*,const float*,const double*,float*,float*,double*,double*);
typedef void (*film)(const mjModel*,mjData*,void*,const double*,const double*,const float*,const int*,const double*,float*,float*,double*,double*);
typedef void (*meter)(const mjModel*,const mjData*,mjData*,int,int,double*);
__declspec(dllexport) int simulate(const mjModel*m,mjData*d,mjData*scratch,void*state,const double*b,const double*P,const float*w,const int*cfg,const double*c,int n,
  void*net,meter measure,double*raw,double*l2arr,double*tim,int lh,int rh,int hint,int*ids){
    float obs[2048]={0},mu[64]={0}; double eff[44],l2[16]={0}; int64_t a,z,tick;
    QueryPerformanceFrequency(&tick);
    for(int t=0;t<n;t++){
        int j=t/4;const double*in=c+j*2;
        if(tim)QueryPerformanceCounter(&a);
        if(cfg)((film)net)(m,d,state,b,P,w,cfg,in,obs,mu,eff,l2);
        else ((actor)net)(m,d,state,b,P,w,in,obs,mu,eff,l2);
        if(tim){QueryPerformanceCounter(&z);tim[j*2]+=(z-a)*1.e6/tick;}
        if(ids)ids[t]=(int)obs[144];
        if(!(t%4)&&l2arr)memcpy(l2arr+j*16,l2,sizeof(l2));
        memcpy(d->ctrl,eff,352);
        if(tim)QueryPerformanceCounter(&a);
        mj_step(m,d);
        if(tim){QueryPerformanceCounter(&z);tim[j*2+1]+=(z-a)*1.e6/tick;}
        if(raw){
            double*u=raw+272*t;measure(m,d,scratch,lh,rh,u);
            if(u[19]||u[4]||u[5]||u[12]||u[13]||u[81]<.55||u[57]<=.9063077870366499||u[66]<=.9063077870366499)return -t-1;
        }else if(d->qpos[1]<.55||d->xmat[13]<=.9063077870366499||d->xmat[31]<=.9063077870366499)return -t-1;
    }
    return n;
}
