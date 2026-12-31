// Lattice. A shared state-feedback dictionary with continuous phase interpolation.
// The inference function receives no example number, future command or trajectory.
#define BASESEA 603345
#define WEIGHT_COUNT 2955897
#define SHR 128
#define NI_R 142
#define NO_R 44
#define TENSOR 0
#define PHASES 8156
static const int knots[131]={52,68,64,60,60,56,52,52,52,52,52,52,52,52,52,52,52,68,64,64,60,56,52,52,52,52,52,52,52,52,52,52,52,136,128,120,112,112,104,104,104,104,104,104,104,104,104,104,104,136,0,72,72,72,76,76,160,0,80,84,88,88,96,104,108,19,19,18,18,17,17,17,17,34,52,104,0,52,52,0,68,64,60,60,56,52,52,52,52,52,52,68,68,64,60,64,64,60,60,60,60,60,56,56,56,56,52,56,56,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52,52};
static const int start[131]={0,52,120,184,244,304,360,412,464,516,568,620,672,724,776,828,880,932,1000,1064,1128,1188,1244,1296,1348,1400,1452,1504,1556,1608,1660,1712,1764,1816,1952,2080,2200,2312,2424,2528,2632,2736,2840,2944,3048,3152,3256,3360,3464,3568,0,3704,3776,3848,3920,3996,4072,0,4232,4312,4396,4484,4572,4668,4772,4880,4899,4918,4936,4954,4971,4988,5005,5022,5056,5108,0,5212,5264,0,5316,5384,5448,5508,5568,5624,5676,5728,5780,5832,5884,5936,6004,6072,6136,6196,6260,6324,6384,6444,6504,6564,6624,6680,6736,6792,6848,6900,6956,7012,7064,7116,7168,7220,7272,7324,7376,7428,7480,7532,7584,7636,7688,7740,7792,7844,7896,7948,8000,8052,8104};
#define RSTART 1.035
#define RANGE 0.265
#define GATE 0.568
#define WIDTH 0.109
#define BASEV 0.662
#define STEPV 0.066
// AetherWalk inference only. Exported from simClear.c
#include <mujoco/mujoco.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#define API __declspec(dllexport)
#define PI 3.14159265358979323846
#define NOBS 384
#define NH 96
#define NZ 64
#define NO 28
#define NA 44
#define NM 32
#define SINGLE ((NOBS+1)*NH+(NH+1)*NZ+(NZ+1)*NO+(NOBS+1)*NO)
#define NROW 18
#define NSTAGES 16
#define NW (3*SINGLE+NSTAGES*NROW*16)
#define TICKS 38
#define PRE 15
#define TS (TICKS*0.02)
#define BW 441.405855
static inline double sq(double x){return x*x;}
static inline double max2(double a,double b){return a>b?a:b;}
static inline double min2(double a,double b){return a<b?a:b;}
static inline double clip(double a,double b,double c){return a<b?b:a>c?c:a;}
static inline double smooth(double u){u=clip(u,0,1);return u*u*(3-2*u);}
static inline double wrap(double a){return a>PI?a-2*PI:a< -PI?a+2*PI:a;}
static inline double yaw(const double*R){return atan2(R[2],R[8]);}
static inline double rx(double c,double s,const double *p){return c*p[0]-s*p[2];}
static inline double rz(double c,double s,const double *p){return s*p[0]+c*p[2];}
static inline double dx(double c,double s,const double *p,const double *q){return c*(p[0]-q[0])-s*(p[2]-q[2]);}
static inline double dz(double c,double s,const double *p,const double *q){return s*(p[0]-q[0])+c*(p[2]-q[2]);}
typedef struct {
    int cycling;double speed_params[16]; double grad;int tick,phase,active,side,first,number,offlen[2],since[2];
    double brake[9],vbrake,ubrake,plateau,latest; int ba;
    double prevDemand;double curve[6];double filt,accelerating,v0,v1,w0,w1,heading,dist0,dist1,fast,slow,travelErr,pathErr;int span;
    double load[2], height[2], peak[2], lastdu[44], lastv[2], anchor[2][3];
    uint64_t rng;
    int duration,begin,stop,change,idx; int fastreturn,advanced,cooling,recoverGate,upper,reentered,arcBand,prevLevel,fromHold; int dwell; double flags[6]; int armAge,arm0;int delayed,avoid;float margin; double entry[8];
    double goal,turn;
} State;
typedef struct {
    int d; double period,u,cp,sp,amp,sv,sw,head,c,s,moving,fr[2],lift[2],swing[2],zf[2],lateral;
} Phase;
typedef struct {
    double idle[44],lo[44],hi[44],ctrlLo[44],ctrlHi[44];
} Box;
static double height(const mjModel*m,const mjData*d,int s){
    double h=1;
    for(int i=20+8*s;i<26+8*s;i++){
        const double *r=d->geom_xmat+9*i,*a=m->geom_size+3*i;
        double low=d->geom_xpos[3*i+1]-(m->geom_type[i]==mjGEOM_BOX?
            a[0]*fabs(r[3])+a[1]*fabs(r[4])+a[2]*fabs(r[5]):a[0]+a[1]*fabs(r[5]));
        h=min2(h,low);
    }
    return h;
}

static void contactSensor(const mjModel*m,const mjData*d,double*f){
    f[0]=f[1]=0;
    for(int i=0;i<d->ncon;i++){
        const mjContact* g=d->contact+i;
        if((g->geom[0]>=1&&g->geom[0]<=4)||(g->geom[1]>=1&&g->geom[1]<=4))continue;
        if(g->geom[0] && g->geom[1])continue;
        int b=m->geom_bodyid[g->geom[0]+g->geom[1]];
        int side=(b==16||b==17)?0:(b==20||b==21)?1:-1;
        if(side<0||g->efc_address<0)continue;
        f[side]+=max2(0,d->efc_force[g->efc_address]);
    }
}
// L2 consumes only the current command. A stride pair advances the command by one footstep at each support exchange.
static int cadence0(double speed){
    double base=clip(floor(37.5-37*(speed-.17)),25,38);
    return (int)(base-(speed>.505)-(speed>.565)-(speed>.642));
}
static void phase0(State*a, double speed,double omega,Phase*p){
    // Angular velocity is read each tick. Integrating its causal low-pass preserves turn area
    // even when a command edge is between two step boundaries.
    a->fast+=.122*(omega-a->fast);
    a->slow+=.060*(a->fast-a->slow);
    a->heading=wrap(a->heading+.02*a->fast);
    a->filt+=.09*(speed-a->filt);
    if(speed>=.02 || !a->active)a->vbrake=0;
    if(a->active && speed<.02 && a->v1>.315 && a->vbrake==0){
        a->vbrake=a->v1; a->ba=a->number;
        a->ubrake=clip((double)a->phase/a->span,0,1);
        double anticip=clip(a->brake[6],-.03,.21)*sq(1.-a->ubrake);
        anticip=min2(anticip,a->v1-.301);
        a->dist1*=1.-anticip/a->v1; a->v1-=anticip;
    }
    if(a->active&&a->phase>=a->span){
        a->number++;a->phase=0;a->side=-a->side;
        a->v0=a->v1;a->dist0=a->dist1;
        a->v1=clip(speed+clip((speed-a->filt)*(speed<a->filt?(0.7767277488428044):1.22),-.064,.064),max2(a->v0-(0.14674995780085417),0),a->v0+.172);
        if(speed<.02){
            a->v1=0.;
            if(a->vbrake>0. && a->number-a->ba==1){
                const double *b=a->brake;
                a->v1=clip(b[0]+b[1]*(a->vbrake-.50)+b[2]*(a->ubrake-.5),.191,.304);
            }
        }
        if(a->v1==0&&a->v0==0)a->active=0;
        double k=(a->v1<a->v0&&a->v1>.32)?(0.2918701187776681):.4;
        a->span=cadence0(a->v1>0?k*a->v0+(1.-k)*a->v1:.82*a->v0);
        if(a->vbrake>0.){
            int t=a->number-a->ba;
            const double *b=a->brake;
            if(t==1)a->span=(int)clip(a->span+round(b[3]+b[4]*(a->vbrake-.50)),23,39);
            if(t==2)a->span=(int)clip(a->span+round(b[5]),28,40);
        }
        a->dist1=a->v1*cadence0(a->v1)*.02;
    }
    if(!a->active && speed>.02){
        a->active=1; a->phase=-PRE; a->side=a->first; a->v0=0;
        a->v1=clip(speed,.205,.241);
        a->span=cadence0(.85*a->v1);a->dist0=0;a->dist1=a->v1*cadence0(a->v1)*.02;
    }
    double u=a->active?(double)a->phase/a->span:0;
    a->w0=a->slow;a->w1=a->fast;
    p->period=a->active?.02*a->span:TS;
    double q=clip(u,0,1), amp=a->active?smooth((a->phase+PRE)/(double)PRE):0;
    double b=a->v1>0?1:1-smooth((q-.65)/.35);
    double ramp=a->v0>0?1:smooth((q+.14)/.50);
    double X=PI*q;
    p->u=u;p->d=a->side;p->moving=a->active;
    p->amp=amp*b;
    p->cp=cos(X)*amp*b; p->sp=sin(X)*amp*b;
    p->sv=.5*(a->dist0+a->dist1)/p->period*ramp*b; p->sw=a->fast*ramp*b;
    p->sv+=clip((speed-a->filt)*(speed<a->filt?(-0.057572137170160895):.23),-.037,.037)*ramp*b;
    if(a->vbrake>0.){
        int stage=a->number-a->ba;
        p->sv+=ramp*b*clip(stage==0?a->brake[7]:stage==1?a->brake[8]:0.,-.093,.064);
    }
    p->head=a->heading;
    p->c=cos(p->head);p->s=sin(p->head);
    double su=clip((q-.105)/.79,0,1);
    double h=sq(sin(PI*su));
    double sw=smooth((q-.055)/.15)*(1-smooth((q-.795)/.15))*p->amp;
    p->lateral=-p->d*.026*p->sp;
    for(int i=0;i<2;i++){
        int k=(1-2*i)*a->side;
        p->swing[i]=k>0?sw:0;
        p->lift[i]=k>0?h*p->amp:0;
        p->fr[i]=.5-.5*k*(smooth((q-.01)/.17)*(1-smooth((q-.82)/.17)))*p->amp;
        double z0=-k*.5*a->dist0;
        double delta=k>0?(a->dist0+a->dist1)*smooth(su):0;
        p->zf[i]=(z0+delta-.5*(a->dist0+a->dist1)*q);
    }
}

static int cadence(double speed){
    double base=clip(floor(37.5-37*(speed-.17)),25,38);
    if(speed>1.135)return (int)clip(22.49-(speed-.718)/.091,13,22);
    if(speed>.733)return (int)clip(22.49-(speed-.733)/0.079,13,22);
    return (int)(base-(speed>.505)-(speed>.565)-(speed>.642));
}


// Step-frequency limit and numerical speed bins on the return path.
static const double cool_bin[]={1.124,1.082,1.042,1.002,.964,.926,.86,.794,.728,.662,.55,.478,.458};
static const int cool_ticks[]={17,18,18,18,19,19,20,21,22,22,24,26,27};
static int coolindex(double value){
    int j=0;while(j<12 && value<.5*(cool_bin[j]+cool_bin[j+1]))j++;
    return j;
}

#define LEVELS 18
static const double levels[LEVELS]={1.124,1.202,1.281,1.35,1.416,1.479,1.539,1.596,1.653,1.710,1.766,1.822,1.855,1.901,1.954,2.013,2.052,2.11};
static int binv(double v){
    int k=0;while(k+1<LEVELS&&v>.5*(levels[k]+levels[k+1]))k++;
    return k;
}
static double pace(double old,double demand,double filt,int adapt){
    int k=binv(old);
    double lead=demand-filt;
    if(k==0 && (demand<1.181 || lead<-.006))return levels[0];
    if(k>=11){
        if(k==16 && lead<-.0018 && (demand<2.039 || adapt))return demand<2.039?levels[14]:levels[16];
        if(lead<-.0018 && demand<levels[k]+.047)return levels[k-1];
        if(k==11 && lead>.00001 && demand<1.837)return levels[k];
        double aim=demand+clip(.61*lead,-.024,.024);
        if(k<LEVELS-1 && aim>.5*(levels[k]+levels[k+1])+.002)return levels[k+1];
        if(k>11 && aim<.5*(levels[k]+levels[k-1])-.002)return levels[k-1];
        if(k>11 || (demand>1.783 && lead>=-.014))return levels[k];
    }
    if(k>0 && k<=11 && lead<-.014 && demand<levels[k]+.136)return levels[k-1];
    if(k<LEVELS-1 && (demand>levels[k]+(k>=11?.024:.016) || (k<11 && lead>.017 && demand>levels[k]-.136)))return levels[k+1];
    if(k>0 && (demand<levels[k]-(k>11?.024:.016) || (k<11 && lead<-.017 && demand<levels[k]+.136)))return levels[k-1];
    return levels[k];
}

static void phase(State*a, double speed,double omega,Phase*p){
    double rise=speed-a->prevDemand;a->prevDemand=speed;
    a->grad+=.27*(clip(rise*50,-.4,.4)-a->grad);
    if(speed<1.793 || speed>2.069)a->cycling=0;
    int rising=rise>(a->cooling?.00365:.004662) && speed>1.115;
    // Angular velocity is read each tick. Integrating its causal low-pass preserves turn area
    // even when a command edge is between two step boundaries.
    double omega_filter=.122;
    if(a->v1>1.79 && a->speed_params[14]>.01){
        double z=clip((a->v1-1.84)/.18,0.,1.);
        omega_filter=(1.-z)*a->speed_params[14]+z*a->speed_params[15];
    }
    a->fast+=omega_filter*(omega-a->fast);
    a->slow+=.060*(a->fast-a->slow);
    a->heading=wrap(a->heading+.02*a->fast);
    a->filt+=.09*(speed-a->filt);
    if(speed>=.02 || !a->active)a->vbrake=0;
    if(a->active && speed<.02 && a->v1>.315 && a->vbrake==0){
        a->vbrake=a->v1; a->ba=a->number;
        a->ubrake=clip((double)a->phase/a->span,0,1);
        double anticip=clip(a->brake[6],-.03,.21)*sq(1.-a->ubrake);
        anticip=min2(anticip,a->v1-.301);
        a->dist1*=1.-anticip/a->v1; a->v1-=anticip;
    }
    if(a->active&&a->phase>=a->span){
        a->number++;a->phase=0;a->side=-a->side;
        a->v0=a->v1;a->dist0=a->dist1;
        a->v1=clip(speed+clip((speed-a->filt)*(speed<a->filt?(0.7767277488428044):1.22),-.064,.064),max2(a->v0-(0.14674995780085417),0),a->v0+.172);
        if(a->v0>1.125 || (a->v0>1.123 && (speed>1.141 || rising))){
            a->v1=(a->v0<1.125 && rising)?levels[1]:pace(a->v0,speed,a->filt,a->speed_params[0]>0.);
            const double*hz=a->speed_params;
            int current=binv(a->v0);
            if(hz[0]>0 && current>=11 && current<=15 && speed>=1.793 && speed<2.06){
                int prev=a->prevLevel;
                if(current==11 && prev==current && a->grad>.009 && speed<1.875)a->cycling=1;
                if(a->cycling){
                    double aim=speed+clip(a->grad*(a->grad>0?hz[1]:hz[2]),-.075,.075)+hz[3];
                    int up=current<15 && aim>.5*(levels[current]+levels[current+1])+hz[4];
                    int dn=current>11 && aim<.5*(levels[current]+levels[current-1])+hz[5];
                    if(current>11 && current<=14 && prev<current && hz[6+current-12]>.5)up=0;
                    if(prev<current && hz[9]>.5)dn=0;
                    if(current==15&&hz[10]>.5&&a->side>0)dn=0;
                    if(current==15&&hz[10]<-.5&&a->side<0)dn=0;
                    int low=hz[11]>.5?12:11;
                    if(current==11 && speed<1.839 && a->grad>=0 && hz[12]>.5)low=11;
                    int k=(int)clip(current+up-dn,low,15);
                    if(current==11 && prev!=11 && k==12 && hz[13]>.5)k=11;
                    a->v1=levels[k];
                }
            }
        }else if(speed>=BASEV-.016 || a->v0>BASEV+.001){
            int prev=(int)round((a->v0-BASEV)/STEPV);
            double aim=speed+clip((speed<a->filt?a->flags[5]:a->flags[4])*(speed-a->filt),-.024,.024);
            int demand=(int)round((aim-BASEV)/STEPV);
            int next=(prev<0 || a->v0<BASEV-.006)?0:(int)clip(demand,prev-1,prev+1);
            if(a->number-a->arm0==1 && a->v0>.645 && a->v0<.87)
                next=(int)clip(next,1,a->entry[2]);
            if(a->number-a->arm0==2 && a->entry[3]>.5 && a->v0>.72 && a->v0<.795)next=prev;
            if(a->dwell>0 && abs(next-prev)>0){next=prev;a->dwell--;}
            else a->dwell=0;
            if(next!=prev && next>=0 && next<8){
                int mask=(int)a->flags[next<prev?3:2];
                if(mask&(1<<next))a->dwell=1;
            }
            if(next==6 && prev==7 && speed>=1.010 && a->avoid && !a->delayed){
                next=prev;a->delayed=1;
            }else a->delayed=0;
            a->v1=BASEV+max2(0,next)*STEPV;
            if(a->v0<BASEV-.16)a->v1=a->v0+.16;
        }else if(a->v1>BASEV)a->v1=BASEV;
        if(speed<.02){
            a->v1=0.;
            if(a->vbrake>0. && a->number-a->ba==1){
                const double *b=a->brake;
                a->v1=clip(b[0]+b[1]*(a->vbrake-.50)+b[2]*(a->ubrake-.5),.191,.304);
            }
        }
        if(a->v1==0&&a->v0==0)a->active=0;
        double k=(a->v1<a->v0&&a->v1>.32)?(0.2918701187776681):.4;
        if(a->v0>1.125 && a->v0<1.80 && fabs(rise)<.00016 && fabs(speed-a->v0)<.041){
            int nearby=binv(speed);
            if(nearby>=1&&nearby<=10)a->v1=levels[nearby];
            k=(a->v1<a->v0&&a->v1>.32)?.2918701187776681:.4;
        }
        a->span=cadence(a->v1>0?k*a->v0+(1.-k)*a->v1:.82*a->v0);
        if(a->vbrake>0.){
            int t=a->number-a->ba;
            const double *b=a->brake;
            if(t==1)a->span=(int)clip(a->span+round(b[3]+b[4]*(a->vbrake-.50)),23,39);
            if(t==2)a->span=(int)clip(a->span+round(b[5]),28,40);
        }

        if(a->recoverGate==49)a->reentered=1;
        if(a->v0<1.1)a->reentered=0;
        a->recoverGate=-1;
        if(a->v0>2.09)a->upper=1;
        if(a->v0<1.87)a->upper=0;
        if(a->upper && a->v0>2.04 && a->v0<2.09){
            if(speed>=2.038 && speed<=2.072)a->v1=levels[16];
            else if(a->v1<2.05){a->v1=levels[14];a->recoverGate=78;a->upper=0;}
        }
        if(a->cooling && a->v0>1.122 && a->v0<1.126 && a->v1>1.122 && a->v1<1.126)a->recoverGate=49;
        if(a->v0>1.74)a->cooling=1;
        if(a->cooling && a->v0<1.125 && a->v0>.46 && speed>.02 && (speed<1.141 || speed<a->filt)){
            int k=coolindex(a->v0);
            int next=k;
            int dec=speed<cool_bin[k]-.022 || (a->filt-speed>.012 && speed<cool_bin[k]+.128);
            if(k==0)dec=speed<1.109;
            if(k==5)dec=speed<.9255;
            if(k==11)dec=speed<.469;
            if(dec && k<12)next=k+1;
            if(k==0 && k==next)a->recoverGate=49;
            else if(k==5 && k==next)a->recoverGate=56;
            else if(next!=k)a->recoverGate=next<=5?50+next:52+next;
            a->v1=cool_bin[next];
            a->span=next==k?cadence(a->v1):cool_ticks[next];
            if(next==12)a->cooling=0;
        }

        int from=binv(a->v0),to=binv(a->v1),previous=a->prevLevel,arm=a->arcBand;
        a->prevLevel=from;
        if(from==to && from>=1 && from<=10)a->fromHold=1;
        if(from==0 || from>=11)a->fromHold=0;
        a->arcBand=0;
        if(from>=1 && from<=10 && to==from){
            if(previous!=from)a->arcBand=91+4*(from-1);
            else if(arm==91+4*(from-1))a->arcBand=arm+1;
        }else if(from>=1 && from<=10 && previous==from && to==from+1){
            a->arcBand=93+4*(from-1);
        }else if(arm>=93 && (arm-93)%4==0 && (to==from+1 || (from==11&&to==11))){
            a->arcBand=arm+1;
        }
        a->dist1=a->v1*cadence(a->v1)*.02;
    }
    if(!a->active && speed>.02){
        a->active=1; a->phase=-PRE; a->side=a->first; a->v0=0;
        a->v1=clip(speed,.205,.241);
        a->span=cadence(.85*a->v1);a->dist0=0;a->dist1=a->v1*cadence(a->v1)*.02;
    }
    double u=a->active?(double)a->phase/a->span:0;
    a->w0=a->slow;a->w1=a->fast;
    p->period=a->active?.02*a->span:TS;
    double q=clip(u,0,1), amp=a->active?smooth((a->phase+PRE)/(double)PRE):0;
    double b=a->v1>0?1:1-smooth((q-.65)/.35);
    double ramp=a->v0>0?1:smooth((q+.14)/.50);
    double X=PI*q;
    p->u=u;p->d=a->side;p->moving=a->active;
    p->amp=amp*b;
    p->cp=cos(X)*amp*b; p->sp=sin(X)*amp*b;
    p->sv=.5*(a->dist0+a->dist1)/p->period*ramp*b; p->sw=a->fast*ramp*b;
    if(a->v0<BASEV-.001||a->v1<BASEV-.001)p->sv+=clip((speed-a->filt)*(speed<a->filt?(-0.057572137170160895):.23),-.037,.037)*ramp*b;
    if(a->vbrake>0.){
        int stage=a->number-a->ba;
        p->sv+=ramp*b*clip(stage==0?a->brake[7]:stage==1?a->brake[8]:0.,-.093,.064);
    }
    if(max2(a->v0,a->v1)>1.126 && a->v1>0.)p->sv=.5*(a->v0+a->v1);
    p->head=a->heading;
    p->c=cos(p->head);p->s=sin(p->head);
    double su=clip((q-.105)/.79,0,1);
    double h=sq(sin(PI*su));
    double sw=smooth((q-.055)/.15)*(1-smooth((q-.795)/.15))*p->amp;
    p->lateral=-p->d*.026*p->sp;
    for(int i=0;i<2;i++){
        int k=(1-2*i)*a->side;
        p->swing[i]=k>0?sw:0;
        p->lift[i]=k>0?h*p->amp:0;
        p->fr[i]=.5-.5*k*(smooth((q-.01)/.17)*(1-smooth((q-.82)/.17)))*p->amp;
        double z0=-k*.5*a->dist0;
        double delta=k>0?(a->dist0+a->dist1)*smooth(su):0;
        p->zf[i]=(z0+delta-.5*(a->dist0+a->dist1)*q);
    }
}
static inline void soleVel(const mjData*d,int i,double *v){
    int b=16+4*i;
    const double *p=d->xpos+3*b,*r=d->xmat+9*b,*u=d->cvel+6*b,*c=d->subtree_com+3;
    double x=p[0]-.136*r[1]+.01*r[2]-c[0];
    double y=p[1]-.136*r[4]+.01*r[5]-c[1];
    double z=p[2]-.136*r[7]+.01*r[8]-c[2];
    v[0]=u[3]+u[1]*z-u[2]*y;
    v[1]=u[4]+u[2]*x-u[0]*z;
    v[2]=u[5]+u[0]*y-u[1]*x;
}
static void observe(const mjModel*m,mjData*d,State*a,Phase*p,float *out){
    const double *pel=d->xpos+3,*com=d->subtree_com+3,*v=d->subtree_linvel+3,*pr=d->xmat+9,*cr=d->xmat+27,*vel=d->qvel,*q=d->qpos+7;
    double c=p->c,s=p->s;
    for(int i=0;i<2;i++){
        int sign=1-2*i,r=sign*p->d;
        float *o=out+i*NOBS;
        double u=clip(p->u,0,1);
        *o++=p->amp; *o++=r*p->cp; *o++=r*p->sp;
        *o++=p->amp*sin(2*PI*u); *o++=p->amp*cos(2*PI*u);
        *o++=p->lift[i]; *o++=p->lift[1-i]; *o++=p->swing[i];*o++=p->swing[1-i];
        *o++=p->zf[i]*8; *o++=p->zf[1-i]*8;
        *o++=p->amp*a->v0*3;*o++=p->amp*a->v1*3;*o++=p->sv*3;
        *o++=sign*p->amp*a->w0*3;*o++=sign*p->amp*a->w1*3;
        *o++=sign*p->sw*3;
        *o++=sign*rx(c,s,v)*6;*o++=v[1]*5;*o++=rz(c,s,v)*3;
        *o++=sign*rx(c,s,vel)*4;*o++=vel[1]*4;*o++=rz(c,s,vel)*3;
        *o++=vel[3]*.55;*o++=sign*vel[4]*.7;*o++=sign*vel[5]*.55;
        *o++=sign*(c*pr[1]-s*pr[7])*10;
        *o++=(s*pr[1]+c*pr[7])*10;*o++=sign*wrap(yaw(pr)-p->head)*6;
        *o++=sign*(c*cr[1]-s*cr[7])*9;*o++=(s*cr[1]+c*cr[7])*9;
        *o++=sign*wrap(yaw(cr)-p->head)*6;*o++=(pel[1]-.75)*35;
        for(int j=0;j<3;j++){
            int sg=j?sign:1;
            *o++=sg*q[j]*10;*o++=sg*vel[j+6]*.7;*o++=sg*d->ctrl[j]*8;
        }
        for(int h=0;h<2;h++){
            int x=h^i,fb=16+4*x,idx=30+7*x;
            const double *ft=d->xpos+3*fb,*fr=d->xmat+9*fb;
            *o++=sign*dx(c,s,ft,com)*10;
            *o++=dz(c,s,ft,com)*8;
            *o++=clip(a->height[x]*25,0,2);
            *o++=sign*(c*fr[1]-s*fr[7])*5; *o++=(s*fr[1]+c*fr[7])*5;
            *o++=sign*wrap(yaw(fr)-p->head)*5;
            *o++=min2(1.3,a->load[x]/BW);
            for(int j=0;j<6;j++){
                const double sc[]={3,8,6,2,4,6};
                *o++=q[idx+j]*sc[j]; *o++=vel[6+idx+j]*.45;*o++=d->ctrl[idx+j]*sc[j];
            }
            int shoulder=15+9*x;
            *o++=q[shoulder]*5;*o++=vel[6+shoulder]*.6;*o++=d->ctrl[shoulder]*5;
        }
        // Velocity and shift errors, phase lead terms
        *o++=(rz(c,s,v)-p->sv)*6;
        *o++=(sign*rx(c,s,v)+r*.026*PI/p->period*p->cp)*8;
        *o++=sign*p->lateral*25; *o++=r*clip(-p->u*3,0,1)*p->amp;
        *o++=r*p->amp*(a->v0==0); *o++=r*p->amp*(a->v1==0);
        *o++=r*p->sp*p->sv*4; *o++=r*p->cp*p->sv*4;
        *o++=r*p->sp*sign*p->sw*4; *o++=r*p->cp*sign*p->sw*4;
        *o++=r*p->amp*sin(3*PI*u);*o++=r*p->amp*cos(3*PI*u);
        *o++=p->amp*cos(4*PI*u); *o++=p->amp*sin(4*PI*u);
        for(int h=0;h<2;h++){
            int x=h^i;double sv[3];soleVel(d,x,sv);
            *o++=sign*rx(c,s,sv)*3;*o++=sv[1]*3;*o++=rz(c,s,sv)*1.5;
            *o++=q[36+7*x]*4;*o++=q[14+9*x]+1.39626;
            *o++=(q[17+9*x]-.17453)*5;
        }
        *o++=(TS-p->period)*4;*o++=(TS-p->period)*4*p->sp*r;
        *o++=r*p->amp*sin(5*PI*u);*o++=r*p->amp*cos(5*PI*u);
        // Extra numeric context: short reset ramp, support geometry, upper limbs, low-pass velocity errors.
        double fresh=(a->number==0 && !a->active)?1.0:0.0;
        *o++=fresh*(1.-smooth((a->tick-31.)/40.));
        *o++=fresh*(1.-smooth((a->tick-9.)/18.));
        *o++=(dx(c,s,d->xpos+48,d->xpos+60)-.115)*36;
        *o++=(dx(c,s,d->geom_xpos+75,d->geom_xpos+99)-.108)*27;
        *o++=sign*dz(c,s,d->xpos+48,d->xpos+60)*4;
        *o++=sign*dz(c,s,d->geom_xpos+75,d->geom_xpos+99)*4;
        *o++=sign*dx(c,s,d->xpos+3*(9+i*4),pel)*6-1.;
        *o++=dz(c,s,d->xpos+3*(9+i*4),pel)*9;
        *o++=sign*wrap(a->heading-yaw(pr))*10;
        *o++=sign*wrap(a->heading-yaw(cr))*10;
        *o++=r*p->amp*clip((p->u-.69)/.25,0,1);
        *o++=p->amp*r*exp(-sq((p->u-.845)/.14));
        *o++=r*p->amp*exp(-sq((p->u-.10)/.17));
        *o++=a->travelErr*33;*o++=sign*a->pathErr*25;
        *o++=a->fast*sign*3;
        double speedgate=clip((p->sv-.28)/.29,0,1.4);
        double sf=sign*p->sw;
        double leave=p->amp*exp(-sq((u-.132)/.111));
        double approach0=p->amp*exp(-sq((u-.665)/.147));
        double brake=p->amp*exp(-sq((u-.844)/.115));
        double land=p->amp*exp(-sq((u-.984)/.097));
        for(int j=0;j<2;j++){
            double gate=(r==1-2*j)?speedgate:0.;
            *o++=gate*leave;*o++=gate*approach0;*o++=gate*brake;*o++=gate*land;
        }
        double outGate=(r>0)?sf:0.;
        *o++=outGate*leave;*o++=outGate*approach0;*o++=outGate*brake;*o++=outGate*land;
        *o++=p->amp*speedgate;*o++=p->amp*speedgate*speedgate;
        *o++=sign*p->amp*speedgate*p->sw*3; *o++=p->amp*sq(p->sw*3.);
        // Reset and transition context. Added features feed trainable skip weights, initially zero.
        double initial=(a->v0==0&&a->active)?1.:0.;
        double lead=initial*(r>0);
        double width=dx(c,s,d->xpos+48,d->xpos+60), toe=dx(c,s,d->geom_xpos+75,d->geom_xpos+99);
        double tight=clip((.114-width)*45.,0,1.15),inward=clip((.104-toe)*44.,0,1.3);
        *o++=lead*p->swing[i];*o++=lead*approach0;*o++=lead*brake;*o++=lead*leave;
        *o++=initial*p->amp;*o++=initial*(r<0)*p->amp;
        *o++=p->swing[i]*tight;*o++=p->swing[i]*inward;
        *o++=fresh*(1.-smooth((a->tick-49.)/33.))*tight;
        *o++=fresh*(1.-smooth((a->tick-45.)/32.))*inward;
        *o++=fresh*(1.-smooth((a->tick-32.)/26.));
        *o++=fresh*(1.-smooth((a->tick-4.)/11.));
        double sprint=smooth((p->sv-.49)/.14);
        *o++=(r>0)*sprint*leave;*o++=(r>0)*sprint*approach0;
        *o++=(r>0)*sprint*brake;*o++=(r>0)*sprint*land;
        // Speed-conditioned calibration inputs, with no correction at very low speed.
        const int cn[8]={9,10,11,12,13,104,105,98};
        const float *u0=out+i*NOBS;
        for(int band=0;band<2;band++){
            double gate=band?smooth((p->sv-.46)/.13):smooth((p->sv-.233)/.060);
            for(int j=0;j<8;j++)*o++=gate*u0[cn[j]];
        }
        double phaseV=a->v0+(a->v1-a->v0)*smooth(u);
        double blend=(a->v0>a->v1 && a->v1>.32)?(1.048437829299723):.6;
        double aimV=blend*phaseV+(1.-blend)*p->sv;
        double cycle=u+(r>0?0.:1.);
        double power=smooth((max2(aimV,max2(a->v0,a->v1))-.385)/.135)*p->amp;
        double dvel=(a->v1-a->v0)/.187;
        double reach=exp(-sq((cycle-.676)/.153));
        double brake2=exp(-sq((cycle-.852)/.11));
        double land2=exp(-sq((cycle-.996)/.120));
        double off2=exp(-sq((cycle-1.236)/.151));
        double change=clip(dvel,-1.,1.);
        const double knots[]={reach,brake2,land2,off2};
        *o++=smooth((aimV-.477+((a->v0>a->v1&&a->v1>.32)?(0.004510341232517576):0.))/.116)*p->amp;
        *o++=power;*o++=power*change;*o++=power*sign*p->sw;
        for(int j=0;j<4;j++)*o++=power*knots[j];
        for(int j=0;j<4;j++)*o++=power*change*knots[j];
        for(int j=0;j<4;j++)*o++=power*fabs(change)*knots[j];
        for(int j=0;j<4;j++)*o++=power*knots[j]*clip((aimV-.575)*10,-1,1);
        double corner=smooth((fabs(p->sw)-.212)/.199)*p->amp*smooth((p->sv-.249)/.085);
        double curvefront=(r>0)?corner:0.;
        *o++=curvefront;*o++=curvefront*sign*p->sw;
        *o++=curvefront*p->lift[i];*o++=curvefront*sign*p->sw*p->lift[i];
        *o++=curvefront*leave;*o++=curvefront*sign*p->sw*leave;
        *o++=corner*brake2;*o++=corner*brake2*sign*p->sw;
        *o++=corner*land2;*o++=corner*land2*sign*p->sw;
        *o++=power*(r>0)*p->lift[i];*o++=power*(r<0)*p->lift[1-i];
        // Phase-local input channels for contact training; each weight is shared for every stride.
        double chi=u+(r<0?-1.:0.);
        double vgate=pow(1.-smooth((p->sv-.259)/.087),2.)*p->amp;
        double toeTimes[4]={-.038,.034,.096,.163};
        for(int j=0;j<4;j++){
            double gauss=exp(-sq((chi-toeTimes[j])/.065));
            *o++=vgate*gauss;
            *o++=vgate*gauss*sign*p->sw*2.4;
            *o++=vgate*gauss*clip((p->sv-.222)/.05,-1,1);
            *o++=vgate*gauss*clip((width-.113)*38,-1,1);
        }
        // Contact-approach features. Distinguish a new stride length from steady fast walking.
        double high=smooth((max2(a->v0,a->v1)-.428)/.12);
        double fast=clip((aimV-.49)/.19,0.,1.15);
        double midStance=exp(-sq((cycle-1.28)/.15));
        double settle=exp(-sq((cycle-1.129)/.089));
        double active=exp(-sq((cycle-.116)/.10));
        double take=exp(-sq((cycle-.955)/.108));
        for(int b1=0;b1<4;b1++){
            double h=b1==0?midStance:b1==1?settle:b1==2?active:take;
            *o++=high*h*max2(0.,change);
            *o++=high*h*max2(0.,-change);
            *o++=high*h*fast;
            *o++=high*h*clip((rz(c,s,v)-p->sv)*11.,-1.5,1.5);
        }
        // Learned contact response at weight transfer. Separate braking from stance at steady speed.
        const double rxv=clip((rz(c,s,v)-phaseV)*12,-1.,1.);
        const double decels=smooth((a->v0-.52)/.09)*smooth((a->v0-a->v1-.024)/.086)*(a->v1>.32);
        const double cruise=smooth((p->sv-.565)/.083)*(1-smooth((fabs(a->v0-a->v1)-.02)/.069));
        const double xchange[]={.951,1.007,1.064,1.143};
        for(int j=0;j<4;j++){
            const double h2=exp(-sq((cycle-xchange[j])/.061));
            *o++=h2*decels;
            *o++=h2*cruise;
            *o++=h2*decels*rxv;
            *o++=h2*decels*clip((a->v1-.549)/.071,-1,1);
        }
        // Collecting step. The causal reference has reached zero but the passing foot must still clear the stance foot.
        double home=(a->v0>0. && a->v1==0.)*p->amp;
        double centres[]={.028,.145,.301,.486};
        for(int j=0;j<4;j++){
            double value=home*exp(-sq((u-centres[j])/.131));
            *o++=(r>0)*value;*o++=(r<0)*value;
            *o++=(r>0)*value*clip((a->v0-.225)*30.,-1.,1.);
            *o++=(r>0)*value*clip((.115-width)*45.,-1.,1.);
        }
        double braking=smooth((a->vbrake-.639)/.048)*p->amp;
        int age=a->number-a->ba;
        const double times[]={.677,.838,.965,1.055,1.149,1.245,.096,.282};
        for(int j=0;j<8;j++){
            double t=(j<6)?(age==1&&r>0?u:age==2&&r<0?u+1.:4.):(age==1&&r<0?u:4.);
            double phi=braking*exp(-sq((t-times[j])/(j>=2&&j<=4?.083:.13)));
            *o++=phi;
            *o++=phi*clip((a->vbrake-.522)/.15,-1,1);
            *o++=phi*clip((rz(c,s,v)-p->sv)*9.,-1,1);
            *o++=phi*(a->ubrake-.5)*2.;
        }
        // Higher-speed foot landing and loaded stance. Use measured foot velocity and current speed.
        double loadgate=clip((max2(a->v0,a->v1)-.64)/.122,0.,1.33);
        double fvel[3]; soleVel(d,i,fvel);
        double vxfoot=rz(c,s,fvel);
        const double at[]={.689,.811,.921,.995,1.069,1.151,1.274,1.426};
        for(int j=0;j<8;j++){
            double g=loadgate*exp(-sq((cycle-at[j])/(j<2||j>5?.118:.072)));
            *o++=g;
            *o++=g*clip((a->v1-a->v0)/.077,-1.,1.);
            *o++=g*clip((max2(a->v0,a->v1)-.702)/.075,-1.,1.);
            *o++=g*clip(vxfoot*2.45,-1.,1.);
        }
        // Fast changes of stride length. Protect the loaded leg when braking out of a high-speed plateau.
        double push2=clip((a->v0-a->v1)/.116,0,1.2)*smooth((a->v0-.495)/.085)*(a->v1>.32);
        double und=clip((a->v1-a->v0)/.125,0,1.2)*smooth((a->v1-.535)/.063);
        const double wt[]={.84,.961,1.038,1.125,1.190,1.282};
        for(int j=0;j<6;j++){
            double g2=exp(-sq((cycle-wt[j])/(j==0||j==5?.121:.079)));
            *o++=push2*g2;
            *o++=push2*g2*clip((a->v0-.628)/.081,-1.,1.);
            *o++=und*g2;
            *o++=push2*g2*clip((rz(c,s,v)-p->sv)*11.,-1.5,1.5);
        }
        for(int h=0;h<8;h++)*o++=clip((p->sv-.617)*7.75,0.,1.2)*u0[cn[h]];
        if(o-out!=(i+1)*NOBS) abort();
        for(int k=0;k<NOBS;k++)o[k-NOBS]=clip(o[k-NOBS],-4,4);
    }
}

static void update_errors(mjData*d,State*a,Phase*p){
    const double *v=d->subtree_linvel+3;
    double f=rz(p->c,p->s,v),l=rx(p->c,p->s,v);
    double vl=-.026*PI/p->period*p->d*p->cp;
    a->travelErr=clip((a->active?.984:.84)*a->travelErr+.02*(p->sv-f),-.06,.06);
    a->pathErr=clip((a->active?.984:.84)*a->pathErr+.02*(vl-l),-.06,.06);
}
static inline void layer(const float * restrict x,const float * restrict w,float * restrict y,int ni,int no,int act){
    memcpy(y,w+ni*no,no*sizeof(float));
    for(int i=0;i<ni;i++){
        float v=x[i];
        for(int j=0;j<no;j++)y[j]+=w[i*no+j]*v;
    }
    if(act) for(int j=0;j<no;j++)y[j]=y[j]>0?y[j]:y[j]*.08f;
}
// Shared MLP + trainable affine skip, L/R canonical inputs, 44 independent actuator outputs.
// The last 12 midline values are averaged with their mirrored left/right counterpart.
// No scripted joint or reference action is added to the learned output.
static void expert(const float *o,const float *w,float *y){
    float h[NH],z[NZ],both[NO*2],skip[NO];
    for(int i=0;i<2;i++){
        const float *in=o+i*NOBS;
        layer(in,w,h,NOBS,NH,1);
        layer(h,w+(NOBS+1)*NH,z,NH,NZ,1);
        layer(z,w+(NOBS+1)*NH+(NH+1)*NZ,both+i*NO,NZ,NO,0);
        layer(in,w+(NOBS+1)*NH+(NH+1)*NZ+(NZ+1)*NO,skip,NOBS,NO,0);
        for(int j=0;j<NO;j++)both[i*NO+j]+=skip[j];
    }
    for(int i=0;i<2;i++){
        for(int j=0;j<7;j++)y[i*7+j]=both[i*NO+j];
        for(int j=0;j<9;j++)y[17+i*9+j]=both[i*NO+10+j];
    }
    for(int j=0;j<3;j++)y[14+j]=.5f*(both[7+j]+(j?-1:1)*both[NO+7+j]);
    for(int j=0;j<9;j++)y[35+j]=.5f*(both[19+j]+(j%3?-1:1)*both[NO+19+j]);
}
static void actor(const float *o,const float *w,float *y){
    float rest[NA],fast[NA];
    expert(o,w,y);
    expert(o,w+SINGLE,rest);
    expert(o,w+2*SINGLE,fast);
    float g=o[192];
    for(int j=0;j<NA;j++)y[j]+=(fast[j]-y[j])*g;
    float a=1.f-o[0];
    a=a*a*(3.f-2.f*a);
    for(int j=0;j<NA;j++)y[j]+=(rest[j]-y[j])*a;
}
static const double scale[10]={.24,.115,.18,.29,.19,.13,.22,.12,.115,.16};
static const double aux[9]={.09,.032,.035,.075,.065,.14,.035,.035,.035};
static const int arm[9]={36,12,13,14,16,17,18,19,20};
static void decode(const float *o,const float *y,const Box*b,double *target){
    for(int i=0;i<2;i++){
        for(int j=0;j<7;j++)target[j==6?15+i*9:30+i*7+j]=scale[j]*y[i*7+j];
        for(int j=0;j<9;j++){
            int k=arm[j]+i*(j?9:7);
            target[k]=b->idle[k]+aux[j]*y[17+i*9+j];
        }
    }
    for(int j=0;j<3;j++)target[j]=scale[7+j]*y[14+j];
    for(int j=0;j<9;j++)target[3+j]=(j<3?.065:.035)*y[35+j];
}
static void control(const Box*b,const double*old,const double*want,double*ctrl){
    for(int i=0;i<44;i++){
        double g=clip(old[i]+clip(want[i]-old[i],-.05,.05), max2(b->lo[i],old[i]-.05),min2(b->hi[i],old[i]+.05));
        double norm=(float)clip((g-b->idle[i])/.6,-1.,1.);
        double y=clip(b->idle[i]+norm*.6,max2(b->lo[i],old[i]-.1),min2(b->hi[i],old[i]+.1));
        ctrl[i]=clip(b->idle[i]+.6*(double)(float)((y-b->idle[i])/.6),b->ctrlLo[i],b->ctrlHi[i]);
    }
}

// Shared compact neural residual, conditioned on current speed, acceleration, and proprioception.
// Phase RBF layer with no trajectory or absolute clock. All outputs expressed in the expert's native normalized units.
#define INDEX 16
#define CONTEXT 30
#define NCORR (INDEX*CONTEXT*16)
static void refine(const mjData*d,State*a,Phase*p,const float*weights,float*mu){
    double k=(max2(a->v0,a->v1)-BASEV)/STEPV;
    if(k<=.001)return;
    int band=(int)clip(round(k)-1.,0.,INDEX-1);
    const float*w=weights+band*CONTEXT*16;
    double dv=clip((a->v1-a->v0)/STEPV,-1.,1.);
    const double *v=d->subtree_linvel+3;
    double vf=rz(p->c,p->s,v),target=.5*(a->v1+a->v0);
    for(int i=0;i<2;i++){
        const int r=p->d*(1-2*i);double arg=PI*(p->u+(r<0));
        float z[CONTEXT],out[16]={0};
        for(int j=0;j<12;j++)z[j]=exp(-sq(wrap(arg-PI*j/6.)/.433));
        for(int j=0;j<6;j++){
            double h=exp(-sq(wrap(arg-PI*j/3.)/.694));
            z[12+j]=h*max2(0,dv);z[18+j]=h*max2(0,-dv);
        }
        z[24]=clip((vf-target)*13,-1.3,1.3);
        z[25]=clip((1-2*i)*rx(p->c,p->s,v)*9,-1.3,1.3);
        z[26]=clip(v[1]*6,-1.,1.);
        z[27]=clip(a->load[i]/BW,0.,1.25);
        z[28]=z[24]*sin(arg);z[29]=z[24]*cos(arg);
        for(int j=0;j<CONTEXT;j++){
            float h=z[j];
            for(int k=0;k<16;k++)out[k]+=h*w[j*16+k];
        }
        for(int j=0;j<7;j++)mu[7*i+j]+=out[j];
        for(int j=0;j<3;j++)mu[14+j]+=.5f*(i&&j?-1:1)*out[7+j];
        for(int j=0;j<6;j++)mu[17+9*i+j]+=out[10+j];
    }
}

#define NF 192
#define NS ((NF+1)*NH+(NH+1)*NZ+(NZ+1)*NO+(NF+1)*NO)
static void runobs(const mjModel*m,mjData*d,State*a,Phase*p,const float *o,float*obs){
    const double *v=d->subtree_linvel+3;
    double speed=.5*(a->v0+a->v1),run=smooth((speed-RSTART)/RANGE);
    for(int i=0;i<2;i++){
        int sign=1-i*2,r=sign*p->d;
        float*u=obs+i*NF;
        memcpy(u,o+i*NOBS,160*sizeof(float));
        double q=p->u+(r<0);
        double sk=clip((speed-.67)*2.,-.3,3.);
        double change=clip((a->v1-a->v0)*8.,-1.,1.);
        double vel=clip((rz(p->c,p->s,v)-speed)*6,-1.8,1.8);
        double sx=sign*rx(p->c,p->s,v)*6;
        u[160]=sk;u[161]=run;u[162]=change;u[163]=vel;
        u[164]=sk*r*p->sp;u[165]=sk*r*p->cp;
        u[166]=run*r*p->sp;u[167]=run*r*p->cp;
        u[168]=run*sin(2*PI*q);u[169]=run*cos(2*PI*q);
        u[170]=change*r*p->sp;u[171]=change*r*p->cp;
        u[172]=vel*r*p->sp;u[173]=vel*r*p->cp;
        u[174]=sx*r*p->sp;u[175]=sx*r*p->cp;
        for(int k=0;k<8;k++){
            double h=exp(-sq(wrap(PI*(q-k*.25))/.621));
            u[176+k]=h*sk;u[184+k]=h*run;
        }
    }
}
static void fastnet(const float*o,const float*w,float*y){
    float h[NH],z[NZ],both[NO*2],skip[NO];
    for(int i=0;i<2;i++){
        const float *in=o+i*NF;
        layer(in,w,h,NF,NH,1);
        layer(h,w+(NF+1)*NH,z,NH,NZ,1);
        layer(z,w+(NF+1)*NH+(NH+1)*NZ,both+i*NO,NZ,NO,0);
        layer(in,w+(NF+1)*NH+(NH+1)*NZ+(NZ+1)*NO,skip,NF,NO,0);
        for(int j=0;j<NO;j++)both[i*NO+j]+=skip[j];
    }
    for(int i=0;i<2;i++){
        for(int j=0;j<7;j++)y[i*7+j]=both[i*NO+j];
        for(int j=0;j<9;j++)y[17+i*9+j]=both[i*NO+10+j];
    }
    for(int j=0;j<3;j++)y[14+j]=.5f*(both[7+j]+(j?-1:1)*both[NO+7+j]);
    for(int j=0;j<9;j++)y[35+j]=.5f*(both[19+j]+(j%3?-1:1)*both[NO+19+j]);
}
static double lowblend(const State*a){return smooth((.43*a->v0+.57*a->v1-GATE)/WIDTH);}
static double blend(const State*a){
        return smooth((.47*a->v0+.53*a->v1-0.865)/0.131);
    }
    static void combine(const float*o,const float*hiobs,const float*w,const State*a,double g,float*y){
        if(g>=1.)return;
        float mid[44],low[44];double mix=lowblend(a);
        if(mix>0.){
            float in[2*NF];
            memcpy(in,hiobs,2*NF*sizeof(float));
            double speed=.5*(a->v0+a->v1),run=smooth((speed-1.18)/.36);
            for(int i=0;i<2;i++){
                float*u=in+i*NF;
                u[161]=run;u[166]=run*u[2];u[167]=run*u[1];
                u[168]=run*u[3];u[169]=run*u[4];
                if(!run)memset(u+184,0,8*sizeof(float));
            }
            fastnet(in,w+(3*SINGLE),mid);
        }
        if(mix<1.){
            actor(o,w,low);
            if(mix<=0)memcpy(mid,low,NA*sizeof(float));
            else for(int j=0;j<NA;j++)mid[j]=low[j]+(mid[j]-low[j])*(float)mix;
        }
        if(g<=0.)memcpy(y,mid,NA*sizeof(float));
        else for(int j=0;j<NA;j++)y[j]=mid[j]+(y[j]-mid[j])*(float)g;
    }
#define RESLOW 1.39
#define RESW 0.218
#define RATE 0.049
#define BACKBONE ((3*SINGLE)+3*NS+16*32)
static void high_prior(const mjModel*m,mjData*d,State*a,const Box*b,const double*P,const float*weights,
    Phase*p,float*o,float*auxin,float*z,float*mu,double*dest){
    double gate=blend(a);
    if(gate>0.)fastnet(auxin,weights+(3*SINGLE)+NS,mu);
    double m1=P[20]*a->v0+(1.-P[20])*a->v1;
    double high=smooth((m1-P[21])/P[22]);
    if(high>0.){
        float upper[44];fastnet(auxin,weights+(3*SINGLE)+2*NS,upper);
        if(high>=1.)memcpy(mu,upper,44*sizeof(float));
        else for(int i=0;i<44;i++)mu[i]+=high*(upper[i]-mu[i]);
    }
    combine(o,auxin,weights,a,gate,mu);

    double gate2=smooth((m1-1.402)/0.112);
    if(gate2>0.){
        for(int i=0;i<2;i++){
            double arg=PI*(p->u+(p->d*(1-2*i)<0));
            const float *param=weights+(3*SINGLE)+3*NS;
            float z[32]={0},out[16]={0};
            const double *v=d->subtree_linvel+3;
            for(int j=0;j<16;j++)z[j]=exp(-sq(wrap(arg-PI*j/8.)/.308));
            z[16]=exp(-sq(wrap(arg-PI*.105)/.433));
            z[17]=exp(-sq(wrap(arg+PI*.222)/.445));
            z[18]=exp(-sq(wrap(arg-PI*1.16)/.526));
            z[19]=exp(-sq(wrap(arg-PI*.828)/.643));
            z[20]=clip((rz(p->c,p->s,v)-m1)*10,-1.45,1.45);
            z[21]=clip((1-2*i)*rx(p->c,p->s,v)*9,-1.4,1.4);
            z[22]=clip(v[1]*4,-1.35,1.35);
            z[23]=clip(a->load[i]/BW,0.,1.45);
            z[24]=sin(arg)*z[20];z[25]=cos(arg)*z[20];
            z[26]=sin(arg)*z[22];z[27]=cos(arg)*z[22];
            z[28]=clip((m1-1.55)*4,-1.3,1.3);
            z[29]=z[28]*sin(arg);z[30]=z[28]*cos(arg);z[31]=1.;
            for(int j=0;j<32;j++){
                float h=z[j]*gate2;
                for(int k=0;k<16;k++)out[k]+=h*param[16*j+k];
            }
            for(int j=0;j<7;j++)mu[i*7+j]+=out[j];
            for(int j=0;j<3;j++)mu[14+j]+=.5f*(i&&j?-1:1)*out[7+j];
            for(int j=0;j<6;j++)mu[17+9*i+j]+=out[10+j];
        }
    }

    decode(o,mu,b,dest);
    const double alpha=P[0]+.047*smooth((p->sv-.39)/.20);
    for(int i=0;i<2;i++){
        float*h=z+i*NF;
        memcpy(h,auxin+i*NF,NF*4);
        int k=30+i*7;
        for(int j=0;j<7;j++){
            h[128+j]=clip((dest[k+j]-d->ctrl[k+j])*alpha*20,-1.5,1.5);
            h[135+j]=clip(a->lastdu[k+j]*20,-1.,1.);
        }
        int side=1-2*i;double arg=PI*(p->u+(side*p->d<0.));
        double sv[3];soleVel(d,i,sv);
        h[142]=clip(rz(p->c,p->s,sv),-2.5,2.5);h[143]=clip(side*rx(p->c,p->s,sv)*3.,-2,2);
        h[144]=clip(sv[1]*2.5,-2.5,2.5);h[145]=clip(a->load[i]/BW,0,2.5);
        h[146]=clip(a->height[i]*82,-1.5,2.5);h[147]=clip(a->height[1-i]*82,-1.5,2.5);
        h[148]=clip((dx(p->c,p->s,d->xpos+48,d->xpos+60)-.118)*40,-2,2);
        h[149]=clip((dx(p->c,p->s,d->geom_xpos+63,d->geom_xpos+87)-.112)*40,-2,2);
        for(int j=0;j<10;j++)h[150+j]=exp(-sq(wrap(arg-j*PI/5.)/.39));
        h[160]=clip((m1-1.53)*5,-2.,2.);
        h[161]=clip((rz(p->c,p->s,d->subtree_linvel+3)-m1)*12,-2.,2.);
        h[162]=clip((a->v1-a->v0)*14,-1.8,1.8);
        h[163]=clip((d->qpos[1]-.735)*50,-3.,3.);
        h[164]=cos(arg);h[165]=sin(arg);
        for(int j=0;j<13;j++)h[166+j]=exp(-sq(wrap(arg-j*2*PI/13.)/.331));
        for(int j=0;j<13;j++)h[179+j]=h[166+j]*h[160];
    }
}
static void high_adjust(const mjData*d,const State*a,const Phase*p,const Box*b,const double*P,const float*y,double*dest){
    double gate=smooth((.47*a->v0+.53*a->v1-RESLOW)/RESW);
    if(gate==0.)return;
    double alpha=P[0]+.047*smooth((p->sv-.39)/.20),rate[44];
    for(int i=0;i<2;i++){
        for(int j=0;j<6;j++)rate[30+7*i+j]=y[7*i+j];
        rate[15+i*9]=y[7*i+6];
        for(int j=0;j<9;j++)rate[arm[j]+i*(j?9:7)]=(j? .43:1.)*y[17+9*i+j];
    }
    for(int j=0;j<3;j++)rate[j]=.75*y[14+j];
    for(int j=0;j<9;j++)rate[j+3]=.27*y[35+j];
    for(int j=0;j<44;j++){
        double prior=clip(dest[j]-d->ctrl[j],-.05/alpha,.05/alpha);
        dest[j]=d->ctrl[j]+prior+gate*RATE*clip(rate[j],-2.4,2.4)/alpha;
    }
}

static void prior(const mjModel*m,mjData*d,State*a,const Box*b,const double*P,const float*weights,
    Phase*p,float*o,float*auxin,float*z,float*mu,double*dest){
    float high[44];
    high_prior(m,d,a,b,P,weights,p,o,auxin,z,mu,dest);
    fastnet(z,weights+BACKBONE,high);
    high_adjust(d,a,p,b,P,high,dest);
    for(int i=0;i<2;i++){
        float*h=z+i*NF;
        int k=30+i*7;
        const double alpha=P[0]+.047*smooth((p->sv-.39)/.20);
        for(int j=0;j<7;j++)h[128+j]=clip((dest[k+j]-d->ctrl[k+j])*alpha*20,-1.45,1.45);
        h[160]=clip((.5*(a->v0+a->v1)-1.32)*5,-2.,2.);
        for(int j=0;j<13;j++)h[179+j]=h[166+j]*h[160];
    }
}
static void adjust(const mjData*d,const State*a,const Phase*p,const Box*b,const double*P,const float*y,double*dest){
    double vt=.47*a->v0+.53*a->v1;
    double gate=smooth((vt-0.998)/0.142)*(1.-smooth((vt-1.538)/.242));
    if(gate==0.)return;
    double alpha=P[0]+.047*smooth((p->sv-.39)/.20),rate[44];
    for(int i=0;i<2;i++){
        for(int j=0;j<6;j++)rate[30+7*i+j]=y[7*i+j];
        rate[15+i*9]=y[7*i+6];
        for(int j=0;j<9;j++)rate[arm[j]+i*(j?9:7)]=(j? .43:1.)*y[17+9*i+j];
    }
    for(int j=0;j<3;j++)rate[j]=.75*y[14+j];
    for(int j=0;j<9;j++)rate[j+3]=.27*y[35+j];
    for(int j=0;j<44;j++){
        double prior=clip(dest[j]-d->ctrl[j],-.05/alpha,.05/alpha);
        dest[j]=d->ctrl[j]+prior+gate*0.047*clip(rate[j],-2.4,2.4)/alpha;
    }
}
// Phase-local, load-conditioned neural correction at the last fraction of a stance.
#define SHOE 480
static void sole_head(const mjData*d,const State*a,const Phase*p,const float*w,float*mu){
    double top=smooth((fmax(a->v0,a->v1)-1.07)/.045);
    if(!top)return;
    double dv=clip((a->v1-a->v0)/.066,-1.,1.);
    double v0=rz(p->c,p->s,d->subtree_linvel+3);
    for(int i=0;i<2;i++){
        int sg=(1-2*i)*p->d;
        double q=p->u+(sg<0);float x[48]={0},y[10]={0};
        double vel[3];soleVel(d,i,vel);
        double unload=clip((183-a->load[i])/188.,0.,1.);
        double toey=clip((.001-a->height[i])*460.,-1.5,1.5);
        double verr=clip((v0-.5*(a->v1+a->v0))*24,-1.4,1.4);
        double pull=clip(vel[1]*4,-1.3,1.3);
        for(int k=0;k<6;k++){
            double chi=k<3?q:q-1.;
            double time=k<3?.10+.067*k:.16+.096*(k-3);
            double ph=top*exp(-sq((chi-time)/(k<3?.052:.088)));
            x[k]=ph;x[k+6]=ph*unload;x[k+12]=ph*toey;x[k+18]=ph*pull;
            x[k+24]=ph*verr;x[k+30]=ph*max2(0.,-dv);
            x[k+36]=ph*max2(0.,-dv)*verr;x[k+42]=ph*max2(0.,dv);
        }
        for(int j=0;j<48;j++){
            if(!x[j])continue;
            for(int k=0;k<10;k++)y[k]+=w[j*10+k]*x[j];
        }
        for(int k=0;k<6;k++)mu[7*i+k]+=y[k];
        mu[17+i*9]+=y[6];mu[7*i+6]+=y[7];mu[14]+=.5f*y[8];mu[16]+=.5f*(1-2*i)*y[9];
    }
}


// Learned transition-risk head. Inputs are the current sensors and phase; one forward pass.
// This block does not query future commands, simulate alternatives, or store controller trajectories.
#define RIN 128
#define RWIDTH 48
#define RDEPTH 24
#define RN (2*RIN+(RIN+1)*RWIDTH+(RWIDTH+1)*RDEPTH+RDEPTH+1)
#define OFFSET (NW+NCORR+BACKBONE+NS+SHOE)
static void riskfeatures(const mjModel*m,const mjData*d,const State*a,float*out){
    const double*pr=d->xmat+9,*tr=d->xmat+27,*com=d->subtree_com+3,*v=d->subtree_linvel+3;
    const double c=cos(a->heading),s=sin(a->heading);
    const int r=-a->side;
    double load[2];contactSensor(m,d,load);
    for(int k=0;k<RIN;k++)out[k]=0.f;
    int k=0;
    out[k++]=r;out[k++]=d->qpos[1];out[k++]=r*rx(c,s,v);out[k++]=v[1];out[k++]=rz(c,s,v);
    out[k++]=r*rx(c,s,d->qvel);out[k++]=d->qvel[1];out[k++]=rz(c,s,d->qvel);
    for(int j=3;j<6;j++)out[k++]=(j>3?r:1)*d->qvel[j];
    for(int i=0;i<2;i++){
        const double*t=i?tr:pr;
        out[k++]=r*wrap(yaw(t)-a->heading);out[k++]=r*(c*t[1]-s*t[7]);out[k++]=s*t[1]+c*t[7];
    }
    for(int j=0;j<3;j++){
        int side=j?r:1;
        out[k++]=d->qpos[7+j]*side;out[k++]=d->qvel[6+j]*side;out[k++]=d->ctrl[j]*side;
    }
    out[k++]=a->travelErr;out[k++]=r*a->pathErr;
    for(int h=0;h<2;h++){
        int i=h^(r<0);
        const double*f=d->xpos+3*(16+4*i),*t=d->xmat+9*(16+4*i);
        double fv[3];soleVel(d,i,fv);
        out[k++]=load[i]/BW;out[k++]=height(m,d,i);
        out[k++]=r*dx(c,s,f,com);out[k++]=f[1];out[k++]=dz(c,s,f,com);
        out[k++]=r*wrap(yaw(t)-a->heading);out[k++]=r*(c*t[1]-s*t[7]);out[k++]=s*t[1]+c*t[7];
        out[k++]=r*rx(c,s,fv);out[k++]=fv[1];out[k++]=rz(c,s,fv);
        for(int j=0;j<7;j++){
            int j0=30+7*i+j;
            out[k++]=d->qpos[7+j0];out[k++]=d->qvel[6+j0];out[k++]=d->ctrl[j0];out[k++]=a->lastdu[j0];
        }
        for(int j=0;j<3;j++){
            int j0=15+9*i+j;out[k++]=d->qpos[7+j0];out[k++]=d->qvel[6+j0];out[k++]=d->ctrl[j0];
        }
    }
    out[k++]=dx(c,s,d->xpos+48,d->xpos+60);out[k++]=dx(c,s,d->geom_xpos+63,d->geom_xpos+87);
    out[k++]=dx(c,s,d->geom_xpos+75,d->geom_xpos+99);out[k++]=a->v0;
    if(k!=RIN)abort();
}
static float riskhead(const float*in,const float*w){
    float x[RIN],h[RWIDTH],b[RDEPTH],y[1];
    for(int j=0;j<RIN;j++)x[j]=clip((in[j]-w[j])*w[RIN+j],-5.,5.);
    w+=2*RIN;layer(x,w,h,RIN,RWIDTH,1);w+=(RIN+1)*RWIDTH;
    layer(h,w,b,RWIDTH,RDEPTH,1);w+=(RWIDTH+1)*RDEPTH;layer(b,w,y,RDEPTH,1,0);return y[0];
}

#define WIDEIN 12
#define WIDEN (WIDEIN*6*2)
static void width_net(const mjData*d,const State*a,const Phase*p,const float*w,double*dest){
    double v=.5*(a->v0+a->v1);
    int high=v>=1.20;
    if(!a->advanced || (!high&&!a->fastreturn))return;
    double gate=high?smooth((v-1.213)/.092)*(1.-smooth((v-1.515)/.124)):smooth((v-.798)/.08)*(1.-smooth((v-1.089)/.105));
    if(gate<=0.)return;
    for(int i=0;i<2;i++){
        double q=p->u+(p->d*(1-2*i)<0);
        double width=dx(p->c,p->s,d->xpos+48,d->xpos+60);
        double speed=clip((v-(high?1.405:1.0))*7,-1.,1.);
        double variation=clip((a->v1-a->v0)*14.,-1.,1.);
        double legs=clip((width-.127)*49,-1.3,1.3);
        double side=clip((1-2*i)*rx(p->c,p->s,d->subtree_linvel+3)*13,-1.5,1.5);
        double fy=clip((a->height[i]-.029)*46,-1.3,1.3);
        float z[WIDEIN],mu[6]={0};
        for(int k=0;k<6;k++)z[k]=exp(-sq(wrap(PI*(q-(.101+.136*k)))/.432));
        z[6]=z[2]*speed;z[7]=z[3]*speed;z[8]=z[2]*variation;z[9]=z[3]*legs;
        z[10]=z[2]*side;z[11]=z[3]*fy;
        for(int k=0;k<WIDEIN;k++)for(int j=0;j<6;j++)mu[j]+=z[k]*w[(k+high*WIDEIN)*6+j];
        for(int j=0;j<6;j++)dest[30+i*7+j]+=gate*mu[j];
    }
}

API int size(int k){
    const int sizes[]={sizeof(State),NOBS+2*NF,NH,NZ,NO,NA,NM,NW+NCORR+BACKBONE+NS+SHOE+RN+NS,TICKS,PRE,NS,NF,RN};
    return sizes[k];
}

API void clock_init(State*a,int first){
    memset(a,0,sizeof(State));a->first=first;a->side=first;
}
API void heading_increment(State*a,double inc){ a->heading=wrap(a->heading+inc); }
API void neural_forward(const float*obs,const float*weights,float*mu){
    actor(obs,weights,mu);
}

// Measured toe release in the fast walking band. The legacy gait never enters this band.
static void inlet(const mjData*d,const State*a,const Phase*p,const float*w,double*want){
    int exit=(a->v0>1.122 && a->v0<1.126 && a->v1>1.056 && a->v1<1.060);
    if(!exit && (a->v1<=.785 || a->v1>.928 || a->v1-a->v0<.028 || a->cooling))return;
    int bank=exit?3:a->v1<.83?0:a->v1<.89?1:2;
    w+=bank*32*10;
    for(int i=0;i<2;i++){
        int sign=1-2*i;
        double q=p->u+(p->d*sign<0);
        float f[32]={0},z[10]={0};
        for(int j=0;j<16;j++)f[j]=exp(-sq(wrap(PI*(q-.125*j))/.364));
        double vel[3];soleVel(d,i,vel);
        f[16]=clip(vel[2]*2.,-1.4,1.4);f[17]=clip(sign*vel[0]*3.,-1.4,1.4);
        f[18]=clip(vel[1]*3.,-1.4,1.4);f[19]=clip(a->load[i]/BW,0.,1.5);f[20]=clip(a->height[i]*90.,-1.,1.);
        f[21]=clip((d->subtree_linvel[5]-.5*(a->v1+a->v0))*24.,-2.,2.);
        f[22]=clip(sign*d->subtree_linvel[3]*9.,-1.5,1.5);f[23]=clip(d->subtree_linvel[4]*4.,-1.5,1.5);
        f[24]=clip((a->v1-.794)*83.,-1.,1.);f[25]=a->advanced;f[26]=clip(a->pathErr*31*sign,-1.,1.);
        f[27]=clip((a->v0-.724)*40.,-1.,1.);f[28]=1.;
        for(int j=0;j<32;j++)for(int l=0;l<10;l++)z[l]+=f[j]*w[10*j+l];
        for(int j=0;j<7;j++)want[30+7*i+j]+=clip(z[j],-.018,.018);
        for(int j=0;j<3;j++)want[j]+=.37*(j?sign:1)*clip(z[7+j],-.018,.018);
    }
}

API void actone(const mjModel*m,mjData*d,State*a,const Box*b,const double*P,const float*weights,const double*command,
  float*o,float*mu,double*dest,double*ctrl,double*l2){
    Phase p;
    int bad=0;
    mj_subtreeVel(m,d);
    contactSensor(m,d,a->load);
    a->height[0]=height(m,d,0);a->height[1]=height(m,d,1);

    memcpy(a->speed_params,P+384,16*sizeof(double));
    memcpy(a->brake,P+11,9*sizeof(double));
    if(!a->active)a->advanced=0;
    memcpy(a->flags,P+27,6*8);memcpy(a->curve,P+54,6*8);
    memcpy(a->entry,P+33,8*8);
    if(!a->advanced && command[0]>P[27] && (a->phase>=a->span || P[28]<.5 || !a->active)){
        a->advanced=1;a->armAge=0;a->arm0=a->number;
        if(a->active&&a->v1>0.){
            a->v1=clip(a->v1,a->entry[0],a->entry[1]);
            a->dist1=a->v1*.02*cadence(a->v1);
        }
    }
    if(!a->advanced){
        double limit=command[0]>.772?.772:command[0];
    double target=limit;
    double bias=clip(.0108+.091*(target-.700),0.,.0185)*smooth((target-.636)/.069);
    if(target!=a->latest || target<.61)a->plateau=max2(0.,a->plateau-.052);
    else a->plateau=min2(1.,a->plateau+.016);
    a->latest=target;
    double insertion=min2(max2(.790-target,0.),bias*smooth((a->plateau-.19)/.81));
    phase0(a,target+insertion,command[1],&p);

        observe(m,d,a,&p,o);actor(o,weights,mu);
        memset(o+2*NOBS,0,4*NF*sizeof(float));decode(o,mu,b,dest);
    }else{
    double target=command[0];
    double bias=clip(.0108+.091*(target-.700),0.,.0185)*smooth((target-.636)/.069);
    if(target!=a->latest || target<.61)a->plateau=max2(0.,a->plateau-.052);
    else a->plateau=min2(1.,a->plateau+.016);
    a->latest=target;
    double insertion=0.;
    a->avoid=0;a->margin=-99.f;
    if(a->active && a->phase>=a->span && a->v1>1.122 && a->v1<1.126 && a->v0>1.122 && a->v0<1.126){
        float feature[128];
        riskfeatures(m,d,a,feature);
        a->margin=riskhead(feature,weights+OFFSET);
        a->avoid=(a->margin>P[41]);
    }
    phase(a,target+insertion*(1.-smooth((target-.694)/.053)),command[1],&p);
    double actual=.45*a->v0+.55*a->v1;
    int dec=a->v1<a->v0;
    if(actual>1.32)a->fastreturn=1;
    if(actual<.79)a->fastreturn=0;
    int armix=a->fastreturn;
    double mix=smooth((actual-P[23+2*armix])/P[24+2*armix]);
    if(mix<1.){
    // The low-speed policy sees compressed numerical intent above the trained range.
    double centre=.5*(a->v0+a->v1),shift=fmax(0.,centre-.754);
    double extra=shift*.85;
    State proxy=*a;Phase c=p;
    proxy.v0-=extra;proxy.v1-=extra;c.sv-=extra;
    c.zf[0]*=1.-extra/fmax(.71,centre);c.zf[1]*=1.-extra/fmax(.71,centre);
    observe(m,d,&proxy,&c,o);
    double align=clip((centre-.70)/.237,0,1.);
    for(int i=0;i<2;i++){
        float *z=o+i*NOBS;
        z[98]-=extra*6.;
        z[19]-=extra*3.;z[22]-=extra*3.;
        z[18]*=1.-align*.22;z[21]*=1.-align*.22;
    }
    if(o[192]==1.f && o[0]==1.f)expert(o,weights+2*SINGLE,mu);else actor(o,weights,mu);
    double centerV=.40*a->v0+.60*a->v1;
    if(centerV>0.703){
        const double *v=d->subtree_linvel+3;
        const double dv=clip((a->v1-a->v0)*12,-1.4,1.4);
        for(int i=0;i<2;i++){
            const int r=p.d*(1-2*i);
            double arg=(p.u+(r<0))*PI;
            float z[NROW]={0},out[16]={0};
            for(int j=0;j<12;j++)z[j]=exp(-sq(wrap(arg-PI*j/6.)/.453));
            z[12]=clip(10*(rz(p.c,p.s,v)-centre),-1.5,1.5);
            z[13]=dv;z[14]=dv*r*p.cp;z[15]=dv*r*p.sp;
            z[16]=clip(v[1]*4,-1.,1.);z[17]=clip((1-2*i)*rx(p.c,p.s,v)*7,-1.,1.);
            for(int k=0;k<NSTAGES;k++){
                double gate=clip((centerV-(0.703+0.071*k))/0.071,0,1);
                if(!gate)break;
                const float*w=weights+3*SINGLE+16*NROW*k;
                for(int j=0;j<NROW;j++){
                    float u=z[j]*gate;
                    for(int h=0;h<16;h++)out[h]+=w[16*j+h]*u;
                }
            }
            for(int k=0;k<7;k++)mu[7*i+k]+=out[k];
            for(int k=0;k<3;k++)mu[14+k]+=.5f*(i&&k?-1:1)*out[7+k];
            for(int k=0;k<6;k++)mu[17+9*i+k]+=out[10+k];
        }
    }
    refine(d,a,&p,weights+NW,mu);
    sole_head(d,a,&p,weights+NW+NCORR+BACKBONE+NS,mu);
    if(a->armAge<a->entry[4]){
        float original[2*NOBS],y[44];observe(m,d,a,&p,original);
        actor(original,weights,y);
        double ramp=smooth((a->armAge+1.)/a->entry[4]);
        for(int j=0;j<44;j++)mu[j]=y[j]+(mu[j]-y[j])*ramp;
    }
    a->armAge++;
    }
    float *auxin=o+2*NOBS,*z=auxin+2*NF;
    if(mix>0.){
        float fast[44],delta[44];double goal[44];
        const float*hi=weights+NW+NCORR;
        observe(m,d,a,&p,o);runobs(m,d,a,&p,o,auxin);
        prior(m,d,a,b,P,hi,&p,o,auxin,z,fast,goal);
        fastnet(z,weights+OFFSET+RN,delta);
        adjust(d,a,&p,b,P,delta,goal);
        if(mix<1.)decode(o,mu,b,dest);
        for(int i=0;i<44;i++){
            mu[i]=mix>=1.?fast[i]:(float)(mu[i]+mix*(fast[i]-mu[i]));
            dest[i]=mix>=1.?goal[i]:dest[i]+mix*(goal[i]-dest[i]);
        }
    }else{
        memset(auxin,0,4*NF*sizeof(float));
        decode(o,mu,b,dest);
    }
    }
    width_net(d,a,&p,weights+562241,dest);
    update_errors(d,a,&p);
    double want[44];
    for(int j=0;j<44;j++)want[j]=d->ctrl[j]+(P[0]+.047*smooth((p.sv-.39)/.20))*(dest[j]-d->ctrl[j]);
    inlet(d,a,&p,weights+BASESEA+1920,want);
    control(b,d->ctrl,want,ctrl);
    for(int j=0;j<44;j++)a->lastdu[j]=ctrl[j]-d->ctrl[j];
    double f[]={p.d,p.u,p.head,p.sv,p.sw,p.zf[0],p.zf[1],p.fr[0],p.fr[1],p.lift[0],p.lift[1],a->number,a->v0,a->v1,a->w0,a->w1};
    memcpy(l2,f,16*8);
    a->tick++;if(a->active)a->phase++;
}

#define MC_GATE .78
#define MC_WIDTH .32
#define MC_GAIN 0.00985

// Causal neural 200Hz residual. High band retains the full slow policy as a feedforward pathway.
// Actual servo command changes bounded to 0.0125 radians every 5 ms.
#define MC 160
#define MH 64
#define MZ 48
#define MO 10
#define MA 17
#define MW ((MC+1)*MH+(MH+1)*MZ+(MZ+1)*MO+(MC+1)*MO)
#define OLDW (OFFSET+RN+NS)
typedef struct {
    State p;
    double prevFast,prevAlpha,acceleration,braking,hist[4][44];
    double ref[16],delta[44],last[44],target[44],velocity,swing,desired,turn;
    int k,ticks,duration,change,run,experienced;
    uint64_t rng;
} Micro;
static void sense_fast(const mjModel*m,mjData*d,Micro*st,float*o){
    mj_subtreeVel(m,d);
    State*a=&st->p;int k=st->k;
    const double *vel=d->subtree_linvel+3,*pel=d->xpos+3,*pr=d->xmat+9,*tr=d->xmat+27;
    double f[2];contactSensor(m,d,f);
    double p0=st->ref[1]+.25*k/max2(1,a->span);
    double speed=st->velocity,head=st->ref[2],c=cos(head),s=sin(head);
    for(int i=0;i<2;i++){
        int side=1-2*i,r=side*st->ref[0];float*u=o+MC*i,*b=u;
        double phi=PI*(p0+(r<0));
        *u++=sin(phi);*u++=cos(phi);*u++=sin(2*phi);*u++=cos(2*phi);
        *u++=(speed-1.525)*3.26;*u++=(a->v1-a->v0)*17;
        *u++=(rz(c,s,vel)-speed)*16;*u++=side*rx(c,s,vel)*9;*u++=vel[1]*3.;
        *u++=side*rx(c,s,d->qvel)*4;*u++=d->qvel[1]*2.5;*u++=(rz(c,s,d->qvel)-speed)*8;
        for(int j=3;j<6;j++)*u++=(j>3?side:1)*d->qvel[j]*.52;
        *u++=(pel[1]-.746)*38;
        for(int h=0;h<2;h++){
            const double*t=h?tr:pr;
            *u++=side*(c*t[1]-s*t[7])*8;*u++=(s*t[1]+c*t[7])*6-1.;*u++=side*wrap(yaw(t)-head)*6;
        }
        for(int h=0;h<2;h++){
            int j=h^i;double v[3];soleVel(d,j,v);
            int body=16+j*4;const double*pos=d->xpos+body*3,*ft=d->xmat+body*9;
            *u++=side*dx(c,s,pos,d->subtree_com+3)*13;
            *u++=dz(c,s,pos,d->subtree_com+3)*6;
            *u++=(pos[1]-.14)*48;*u++=height(m,d,j)*93;
            *u++=side*wrap(yaw(ft)-head)*5;
            *u++=side*(c*ft[1]-s*ft[7])*8;*u++=(s*ft[1]+c*ft[7])*4;
            *u++=side*rx(c,s,v)*3;*u++=v[1]*3;*u++=rz(c,s,v)*1.3;
            *u++=f[j]/BW;
            for(int t=0;t<7;t++){
                int J=30+7*j+t;
                *u++=d->qpos[7+J]*(t==1||t==5?7:3);
                *u++=d->qvel[6+J]*.54;
                *u++=(d->ctrl[J]-d->qpos[7+J])*6;
                *u++=st->delta[J]*80;
            }
        }
        for(int t=0;t<7;t++){
            int j=30+7*i+t;
            *u++=(st->target[j]-d->ctrl[j])*40;
        }
        *u++=st->k*.66-1.;
        *u++=a->travelErr*22;*u++=side*a->pathErr*25;
        *u++=sin(3*phi);*u++=cos(3*phi);*u++=sin(4*phi);*u++=cos(4*phi);
        *u++=clip((a->v1-1.525)*3.26,-2.,2.)*sin(phi);
        *u++=clip((a->v1-1.525)*3.26,-2.,2.)*cos(phi);
        for(int j=0;j<12;j++)*u++=exp(-sq(wrap(phi-j*PI/6.)/.383));

        // Ground-relative twist of three prospective support points on each foot.
        // Derived from the measured poses and MuJoCo's previous integration velocity, no forward simulation.
        for(int h=0;h<2;h++){
            int j=h^i,fb=16+4*j;
            for(int a0=0;a0<3;a0++){
                int body=fb+(a0==2);
                const double*pos=d->xpos+body*3,*R=d->xmat+body*9;
                const double*vv=d->cvel+body*6,*com=d->subtree_com+3;
                double ly=a0==2?-.036:-.136,lz=a0==0?-.062:a0==1?.080:.068;
                double x=pos[0]+R[1]*ly+R[2]*lz-com[0],y0=pos[1]+R[4]*ly+R[5]*lz,z0=pos[2]+R[7]*ly+R[8]*lz-com[2];
                double y=y0-com[1];
                double vx0=vv[3]+vv[1]*z0-vv[2]*y,vz0=vv[5]+vv[0]*y-vv[1]*x;
                *u++=side*(c*vx0-s*vz0)*3.1;
                *u++=(s*vx0+c*vz0)*2.3;
                *u++=y0*80.;
                *u++=(vv[4]+vv[2]*x-vv[0]*z0)*2.25;
            }
        }
        for(int k=0;k<8;k++){
            double u0=k<4?.025+.078*k:1.395+(k-4)*.119;
            *u++=exp(-sq(wrap(phi-PI*u0)/.197));
        }
        while(u-b<MC)*u++=0.f;
        if(u-b!=MC)abort();
        for(int j=0;j<MC;j++)b[j]=clip(b[j],-4.,4.);
    }
}
static void mnet(const float*in,const float*w,float*y){
    float h[MH],z[MZ],b[2*MO],f[MO];
    for(int i=0;i<2;i++){
        layer(in+MC*i,w,h,MC,MH,1);
        layer(h,w+(MC+1)*MH,z,MH,MZ,1);
        layer(z,w+(MC+1)*MH+(MH+1)*MZ,b+i*MO,MZ,MO,0);
        layer(in+MC*i,w+MW-(MC+1)*MO,f,MC,MO,0);
        for(int j=0;j<MO;j++)b[i*MO+j]+=f[j];
        memcpy(y+7*i,b+i*MO,7*sizeof(float));
    }
    for(int j=0;j<3;j++)y[14+j]=.5f*(b[7+j]+(j?-1:1)*b[MO+7+j]);
}
static void slow_action(const mjModel*m,mjData*d,Micro*st,const Box*b,const double*P,const float*old,const double*cmd){
    float o[2*NOBS+4*NF],y[44];double dest[44];
    double last=st->p.fast;
    actone(m,d,&st->p,b,P,old,cmd,o,y,dest,st->target,st->ref);
    // New standing reflex. One affine proprioceptive output layer feeds the actuator limiter on release from rest.
    if(!st->ticks){
        const float*leaf=old+BASESEA+143552;
        double want[44];
        for(int j=0;j<44;j++){
            double local=d->qpos[j+7]-b->idle[j];
            double arm=d->qpos[7+(j>=37 || (21<=j && j<30)?23:14)]-b->idle[j>=37 || (21<=j && j<30)?23:14];
            double value=leaf[j]+local*leaf[44+j]+arm*leaf[88+j]+leaf[132+j]*(st->target[j]-b->idle[j]);
            want[j]=st->target[j]+value;
        }
        control(b,d->ctrl,want,st->target);
    }

    st->prevFast=last;
    st->prevAlpha+=.46*((st->p.fast-last)*50.-st->prevAlpha);
    st->velocity=.5*(st->p.v0+st->p.v1);
    if(st->p.phase==1){
        st->acceleration=st->p.v1-st->p.v0>.041?st->p.v1-st->p.v0:st->acceleration*.5;
    }
    st->swing=st->ref[1];
    if(st->velocity>P[42])st->run=1;
    if(st->velocity>1.749)st->experienced=1;
    for(int j=0;j<44;j++){st->last[j]=d->ctrl[j];st->delta[j]=(st->target[j]-st->last[j])*.25;}
}
static void integrate_action(const mjData*d,Micro*st,const Box*b,const float*y,double*ctrl){
    double q=st->experienced?1.:smooth((st->velocity-MC_GATE)/MC_WIDTH);
    if(!st->run){memcpy(ctrl,st->target,44*8);return;}
    double want[44];
    for(int j=0;j<44;j++){
        double add=j>=30?y[j-30]:j<3?.57*y[14+j]:0.;
        double speed=st->delta[j]+q*MC_GAIN*clip(add,-2.,2.);
        want[j]=d->ctrl[j]+clip(speed,-.01249999,.01249999);
    }
    control(b,d->ctrl,want,ctrl);
}
static void advance_micro(Micro*s,const double*ctrl){
    s->ticks++;
    if(++s->k==4){
        s->k=0;
        for(int j=0;j<44;j++)s->p.lastdu[j]=ctrl[j]-s->last[j];
    }
}

#define HPARAMS (40*8)
static void landing_corr(const mjData*d,const Micro*st,const float*obs,const float*w,float*y){
    double g=smooth((st->velocity-1.663)/.137)*(1.-smooth((st->velocity-1.832)/.143));
    if(g<=0.)return;
    double ph=st->swing+.25*st->k/max2(1,st->p.span);
    for(int i=0;i<2;i++){
        const float*u=obs+MC*i;
        double angle=PI*(ph+(st->ref[0]*(1-2*i)<0));
        float h[40],out[8]={0};
        for(int k=0;k<26;k++)h[k]=exp(-sq(wrap(angle-PI*k/13.)/.189));
        h[26]=u[6];h[27]=u[7];h[28]=u[8];h[29]=u[25];h[30]=u[32];h[31]=u[31];
        for(int k=0;k<6;k++)h[32+k]=h[26+k]*sin(angle);
        h[38]=clip((st->velocity-1.825)*18,-1.4,1.4);h[39]=1.;
        for(int j=0;j<40;j++)for(int k=0;k<8;k++)out[k]+=g*h[j]*w[j*8+k];
        for(int k=0;k<7;k++)y[i*7+k]+=out[k];
        y[14]+=.5f*out[7];
    }
}

#define BASEW (OLDW+3*MW+HPARAMS+12+WIDEN)
#define DIM 32
#define OUT 10
#define STRIDE (DIM*OUT)
#define BINS 64
static int branch(const Micro *st){
    double a=st->p.v0,b=st->p.v1;
    if(!st->run)return -1;
    int u=binv(a),v=binv(b);
    if(u<v)return v;
    if(u>v)return 16+u;
    if(v>0)return 32+v;
    if(st->velocity>=1.122)return 49;
    if(st->velocity>.76)return 50+(int)clip(round((1.10-st->velocity)/.033),0,10);
    return -1;
}
static void flex(const Micro *st,const float *obs,const float *w,float *mu){
    int id=branch(st);
    if(id<0)return;
    const float*weights=w+BASEW+id*STRIDE;
    for(int i=0;i<2;i++){
        const float *o=obs+i*MC;
        int sign=1-2*i;
        double ph=st->swing+.25*st->k/max2(1,st->p.span)+(sign*st->ref[0]<0);
        float h[DIM],z[OUT]={0};
        for(int j=0;j<16;j++)h[j]=exp(-sq(wrap(PI*(ph-j*.125))/.348));
        h[16]=o[6];h[17]=o[7];h[18]=o[8];h[19]=o[15];h[20]=o[16];h[21]=o[17];h[22]=o[18];
        h[23]=o[22];h[24]=o[23];h[25]=o[25];h[26]=o[31];h[27]=o[32];
        h[28]=o[29];h[29]=o[30];h[30]=o[24];h[31]=1.f;
        for(int j=0;j<DIM;j++)for(int k=0;k<OUT;k++)z[k]+=h[j]*weights[j*OUT+k];
        for(int k=0;k<7;k++)mu[7*i+k]+=z[k];
        for(int k=0;k<3;k++)mu[14+k]+=.5f*(k?sign:1)*z[7+k];
    }
}


// The low-speed experts operate only after high-band activation. Angular cues are signed in each leg's coordinates.
static void cornernet(const Micro*st,const float*obs,const float*w,float*mu){
    const State *a=&st->p;
    if(!st->run || !st->experienced || st->velocity>.52 || st->velocity<.16)return;
    double speed=st->velocity;
    double bend=smooth((speed-.285)/.069)*(1.-smooth((speed-.432)/.061));
    double turn=(1.-smooth((speed-.244)/.06))*smooth((speed-.161)/.034);
    double pace=smooth((speed-.429)/.022)*(1.-smooth((speed-.472)/.025));
    if(!turn && !bend && !pace)return;
    for(int i=0;i<2;i++){
        int sign=1-2*i;
        double q=st->swing+.25*st->k/max2(1,a->span)+(st->ref[0]*sign<0);
        double rate=sign*a->fast,slow=sign*a->slow;
        float v[32];
        for(int j=0;j<16;j++)v[j]=exp(-sq(wrap(PI*(q-.125*j))/.361));
        const int indices[12]={6,7,8,15,16,18,22,23,24,25,31,32};
        for(int j=0;j<12;j++)v[16+j]=obs[i*MC+indices[j]];
        v[28]=rate*2.8;v[29]=slow*2.8;v[30]=(rate-slow)*5.;v[31]=1.f;
        for(int h=0;h<3;h++){
            double scale=h==2?pace:h?turn:bend;
            if(scale<=0.)continue;
            const float *wt=h<2?w+h*960:w+3200+64*8*44+3*32*44;
            double right=clip(slow*3.1,-1.3,1.3),change=clip((rate-slow)*6.,-1.3,1.3);
            float z[10]={0};
            for(int j=0;j<32;j++){
                for(int k=0;k<10;k++)z[k]+=v[j]*(wt[10*j+k]+right*wt[320+10*j+k]+change*wt[640+10*j+k]);
            }
            for(int j=0;j<7;j++)mu[i*7+j]+=scale*z[j];
            for(int j=0;j<3;j++)mu[14+j]+=.5*scale*(j?sign:1)*z[7+j];
        }
    }
}

static void old_head(const mjModel*m,mjData*d,Micro*st,const Box*b,const double*P,const float*w,const double*cmd,
    float*obs,float*mu,double*ctrl,double*l2){

    sense_fast(m,d,st,obs);
    mnet(obs,w+OLDW,mu);
    float base[MA],add[MA];
    memcpy(base,mu,MA*sizeof(float));
    landing_corr(d,st,obs,w+OLDW+MW,mu);
    const float*mix=w+OLDW+2*MW+HPARAMS;
    double band=smooth((st->velocity-1.660)/.139)*(1.-smooth((st->velocity-1.832)/.143));
    if(band>0.){
        mnet(obs,w+OLDW+MW+HPARAMS,add);
        for(int i=0;i<2;i++){
            double q=st->swing+.25*st->k/max2(1.,st->p.span)+(st->ref[0]*(1-2*i)<0);
            double fit=exp(-sq(wrap(PI*(q-mix[0]))/(PI*mix[1])));
            for(int j=0;j<7;j++){
                int k=i*7+j;double a=fit*mix[2+j]+mix[9];
                mu[k]=mu[k]+a*(band*.575*clip(add[k],-2.5,2.5)-mix[10]*(mu[k]-base[k]));
            }
        }
        for(int k=14;k<MA;k++)mu[k]+=mix[11]*(band*.575*clip(add[k],-2.5,2.5)-mix[10]*(mu[k]-base[k]));
    }
    if(st->experienced && st->velocity<1.688){
        double prior=smooth((st->velocity-MC_GATE)/MC_WIDTH);
        double launch=.55*smooth((st->velocity-.386)/.223)*(1.-smooth((st->velocity-1.517)/.171))*P[60];
        if(launch>0.)mnet(obs,mix+12,add);
        for(int j=0;j<MA;j++)mu[j]=prior*clip(mu[j],-2.,2.)+(launch>0.?launch*clip(add[j],-2.5,2.5):0.);
    }
    flex(st,obs,w,mu);
    cornernet(st,obs,w+BASESEA,mu);
    integrate_action(d,st,b,mu,ctrl);
    if(st->run){
        float res[MA]={0};
        flex(st,obs,w+BINS*STRIDE,res);
        double want[44];
        for(int j=0;j<44;j++){
            double add=j>=30?res[j-30]:j<3?.57*res[j+14]:0.;
            want[j]=d->ctrl[j]+clip(ctrl[j]-d->ctrl[j]+.00985*clip(add,-1.6,1.6),-.01249999,.01249999);
        }
        control(b,d->ctrl,want,ctrl);
        for(int j=0;j<MA;j++)mu[j]+=res[j];
    }
}

// One sparse radial basis network. The first layer gates on numeric speed and causal step phase.
// Each activated expert sees the instantaneous posture, velocity and last issued controls.
// A shared affine output layer integrates the activations. There are no stored poses or actions.
#define BASEVEC (BASEW+2*BINS*STRIDE)
#define FTR 143
#define UNIT (FTR*44)
#define CENTRES 32
#define SLOTS 80
#define NEWVEC (BASEVEC+UNIT*CENTRES*SLOTS)
static int sideflip(int j){
    if(j<12)return j;
    if(j<30)return j<21?j+9:j-9;
    return j<37?j+7:j-7;
}
static int sidesign(int j){return j<12 && j%3?-1:1;}
static int newbranch(const Micro*s){
    if(s->run && s->p.arcBand)return s->p.arcBand;
    if(s->run && s->p.upper && binv(s->p.v0)==16 && binv(s->p.v1)==15)return 78;
    if(s->run && binv(s->p.v1)==17)return binv(s->p.v0)==17?75:74;
    if(s->run && binv(s->p.v0)==17)return 77;
    if(s->p.recoverGate>0)return s->p.recoverGate;
    if(!s->run && s->p.advanced){
        double a=s->p.v0,b=s->p.v1;
        if(a>.924 && a<.928 && b>.99 && b<.994)return 65;
        if(a>.99 && a<.994 && b>.99 && b<.994)return 66;
        if(a>.99 && a<.994 && b>1.056 && b<1.060)return 67;
        if(a>1.056 && a<1.06 && b>1.056 && b<1.06)return 68;
        if(a>1.056 && a<1.06 && b>1.122 && b<1.126)return 69;
        if(a>1.122 && a<1.126 && b>1.122 && b<1.126){
            if(s->acceleration>.025)return 70;
            if(s->acceleration>.012)return 71;
            if(s->acceleration>.006)return 72;
            return 73;
        }
    }
    if(s->run && binv(s->p.v0)==16 && binv(s->p.v1)==14)return 0;
    int id=branch(s);
    if(s->p.reentered && id>=1 && id<=11)return 79+id;
    if(id>=49)return -1;
    return id;
}
static void surge(const mjData*d,Micro*st,const Box*b,const double*P,const float*w,int id,float*obs,float*mu,double*ctrl){
    double f[FTR],y[44]={0};
    double lead=st->ref[0],ph=st->swing+.25*st->k/max2(1,st->p.span);
    int flip=lead*P[id>=91?270+(id-91):64+id]<0;
    int centers=CENTRES,loop=(id>=43&&id<=48)||id==49||id==56||id==75;
    double width=P[id>=91?320+(id-91):160+id];
    if(id>=65&&id<=73){centers=10;loop=id==73;}
    if(id>=33 && id<=42)loop=1;
    if(loop){
        ph=.5*(ph+(lead<0));flip=0;centers=2*centers;
    }
    double omega=st->p.fast;
    double heading=st->p.heading+(st->k*.005-.02)*omega;
    double sn=sin(heading*.5),cs=cos(heading*.5);
    const double *q=d->qpos,*v=d->qvel;
    int sign=flip?-1:1;double axis=q[3]*cs+q[5]*sn>=0?1.:-1.;
    f[0]=q[1];f[1]=axis*(q[4]*cs-sn*q[6]);f[2]=sign*axis*(cs*q[5]-sn*q[3]);f[3]=sign*axis*(cs*q[6]+sn*q[4]);
    double c=cos(heading),s=sin(heading);
    f[48]=sign*rx(c,s,v);f[49]=v[1];f[50]=rz(c,s,v);
    f[51]=v[3];f[52]=sign*v[4];f[53]=sign*v[5];
    for(int j=0;j<44;j++){
        int k=flip?sideflip(j):j;int a=flip?sidesign(j):1;
        f[j+4]=a*q[7+k];f[j+54]=a*v[6+k];f[j+98]=a*d->ctrl[k];
    }
    f[142]=1.;
    double denom=0.;
    for(int h=0;h<centers;h++){
        double chi=ph*centers-h;
        if(loop){if(chi>centers*.5)chi-=centers;if(chi< -centers*.5)chi+=centers;}
        if(fabs(chi)>5.*width)continue;
        double r=exp(-sq(chi/width));denom+=r;

        if(st->p.fromHold && (id==10 || id==11 || id==5)){
            int bank=id==5?2:id-10;
            const float*shift=w+BASESEA+3200+64*8*44+(bank*CENTRES+h)*44;
            for(int j=0;j<44;j++)y[j]+=r*shift[j];
        }
        if(id>=43 && id<=48 && omega!=0.){
            const float*rate=(id==43?w+BASESEA+3200:w+BASESEA+3200+64*8*44+3*CENTRES*44+960+(id-44)*64*8*44)+h*8*44;
            double g=(st->k*.25-.5)*(omega-st->prevFast);
            double y0=omega+g,derivative=st->prevAlpha;
            double extra[8]={y0,derivative,y0*y0,y0*derivative,derivative*derivative,g,omega-st->p.slow,omega-st->prevFast};
            for(int a=0;a<8;a++)for(int j=0;j<44;j++)y[j]+=r*extra[a]*rate[a*44+j];
        }
    }
    for(int j=0;j<44;j++)y[j]/=denom;
    denom=1.;
    const float *mean=w+BASESEA+143728;
    const float *bias=mean+142*44;
    const float *codes=bias+PHASES*44;
    const float *basis=codes+PHASES*SHR;
    double proj[142]={0},delta[44]={0};
    const double *vproj=f;
#if TENSOR
    const float *lin=basis,*lout=lin+142*NI_R;
    basis=lout+NO_R*44;
    for(int k=0;k<142;k++)for(int j=0;j<NI_R;j++)proj[j]+=lin[k*NI_R+j]*f[k];
    vproj=proj;
#endif
    // Two nonzero triangular activations on the phase axis.
    int nn=knots[id];double x=ph*nn;int left=(int)floor(x);double t=x-left;
    if(left>=nn){left=nn-1;t=loop?1.:0.;}
    int il=start[id]+left,ir=(left+1==nn)?(loop?start[id]:il):(il+1);
    if(st->p.cycling && (id==12 || id==15)){
        const double *alt=P+400+(id==15?52*44:0);
        for(int j=0;j<44;j++)y[j]+=(1.-t)*alt[(il-start[id])*44+j]+t*alt[(ir-start[id])*44+j];
    }else for(int j=0;j<44;j++)y[j]+=(1.-t)*bias[il*44+j]+t*bias[ir*44+j];
    for(int k=0;k<142;k++)for(int j=0;j<44;j++)y[j]+=mean[k*44+j]*f[k];
    for(int a=0;a<SHR;a++){
        double g=(1.-t)*codes[il*SHR+a]+t*codes[ir*SHR+a];
        const float *m=basis+a*NI_R*NO_R;
        double mid[NO_R]={0};
        for(int k=0;k<NI_R;k++){
            double u=vproj[k];
            for(int j=0;j<NO_R;j++)mid[j]+=u*m[NO_R*k+j];
        }
        for(int j=0;j<NO_R;j++)delta[j]+=g*mid[j];
    }
#if TENSOR
    for(int k=0;k<NO_R;k++)for(int j=0;j<44;j++)y[j]+=lout[k*44+j]*delta[k];
#else
    for(int j=0;j<44;j++)y[j]+=delta[j];
#endif
    double want[44];
    for(int j=0;j<44;j++){
        int k=flip?sideflip(j):j;
        double out=(flip?sidesign(j):1)*y[j]/denom;
        want[k]=(id>=65&&id<=73)?out:d->ctrl[k]+clip(out-d->ctrl[k],-.01249999,.01249999);
        if(j<MA)mu[j]=out;
    }
    for(int k=0;k<MC*2;k++)obs[k]=k<FTR?f[k]:k==FTR?ph:k==FTR+1?id:0.;
    control(b,d->ctrl,want,ctrl);
}
API int msize(int j){const int z[]={sizeof(Micro),MC,MH,MZ,MO,MA,32,WEIGHT_COUNT,MW,OLDW};return z[j];}
API void start_micro(Micro*s,int first){memset(s,0,sizeof(Micro));clock_init(&s->p,first);}
API int isfast(Micro*s){return s->run;}
API int gate(Micro*s){return newbranch(s);}
API void fast_decide(const mjModel*m,mjData*d,Micro*st,const Box*b,const double*P,const float*w,const double*cmd,
    float*obs,float*mu,double*ctrl,double*l2){
    int exit=0;
    if(!st->k){
        slow_action(m,d,st,b,P,w,cmd);
        if(st->p.phase==1){
            st->braking=.5*st->braking+.5*max2(0.,st->p.v0-st->p.v1);
            if(P[62] && st->experienced && st->velocity<=1.1241 && (st->braking<=P[62] || st->velocity<1.123)){
                // At the boundary, reconnect the ordinary walking neural path.
                st->run=0;st->experienced=0;st->p.fastreturn=0;exit=1;
            }
        }
    }
    int id=newbranch(st);
    if(id>=0 && P[id>=91?270+(id-91):64+id]!=0.){
        if(id>=65&&id<=73 && st->k){
            memcpy(ctrl,st->target,44*8);
        }else{
            surge(d,st,b,P,w,id,obs,mu,ctrl);
            if(id>=65&&id<=73)memcpy(st->target,ctrl,44*8);
        }
    }else{
        old_head(m,d,st,b,P,w,cmd,obs,mu,ctrl,l2);
    }
    if(exit){
        // Recalculate first slow goal on the restored path at the next control update.
        double want[44];
        for(int j=0;j<44;j++){
            double a=ctrl[j];
            for(int i=0;i<4;i++)a=clip(a,st->hist[i][j]-.04999997,st->hist[i][j]+.04999997);
            want[j]=a;
        }
        control(b,d->ctrl,want,ctrl);memcpy(st->target,ctrl,44*8);
    }
    memcpy(st->hist[st->k],ctrl,44*8);
    memcpy(l2,st->ref,16*8);
    advance_micro(st,ctrl);
}
