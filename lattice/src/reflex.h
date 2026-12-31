// Reflex signals are causal. No rollout state or appearance of future requests here.
#define UH 32768
#define NF4 88
#define LOCAL 4
#define DECK 96
typedef void (*L3Fn)(const mjModel*,mjData*,Micro*,const Box*,const double*,const float*,const double*,float*,float*,double*,double*);
typedef void (*L3Start)(Micro*,int);
typedef int (*L3Branch)(const Micro*);
typedef struct {
 double n,force,slip,sx,sz,vy,h,toe,heel,hx,hz,hy,tx,tz,ty;
 int geom;
} Foot;
typedef struct {
 Foot a[2];
 double phase,speed,delta,omega,lead,head,cs,sn,v,vside;
 double wHist[2], slipI[2],peakI[2],pforce[2],air[2],stance[2],prevank[2],past[2][12];
 double ridge[32],aux[32],rms[8],lag[44],proposed[44],actual[4][44],keep[44],sensor[NF4];
 double runAge,curveAge,cycleAge,maxRate,turnWas,brakeWas,fastInstant,prevZ,pacc,hiLevel,accum;
 int turnSign,k,fast,id,oldId,slow,seen,armed,edge,calls,exposed,age,previous,ring,fail,enabled;
} Reflex;
typedef struct {
 Micro l3;
 Reflex r;
 L3Fn actor;
 L3Branch branch;
 const double* weights;
 const double* memory;
 double* trace;
 int stride;
} Pair;
API int pairsize(){return (int)sizeof(Pair);}
API int originalsize(){return (int)sizeof(Micro);}
API void begin4(Pair*p,const Box*b,int first,L3Fn actor,L3Start init,L3Branch branch,const double*weights,const double*memory,double*trace,int stride){
 memset(p,0,sizeof(Pair));init(&p->l3,first);p->actor=actor;p->branch=branch;
 p->weights=weights;p->memory=memory;p->trace=trace;p->stride=stride;
 for(int k=0;k<4;k++)memcpy(p->r.actual[k],b->idle,352);
 p->r.id=p->r.oldId=-10;p->r.curveAge=1.e4;p->r.cycleAge=1.e4;
}
static inline double pos4(double v){return max2(0.,v);}
static inline double bump4(double x,double h){return exp(-sq(x/h));}
static inline double band4(double x,double a,double b,double edge){return smooth((x-a)/edge)*smooth((b-x)/edge);}
static inline double sym4(double x){return clip(x,-1.,1.);}
static inline double raise4(double x){return clip(x,0.,1.);}
static inline double norm4(double x,double z){return sqrt(x*x+z*z);}
static inline void point4(const mjModel*m,const mjData*d,int body,const double*pos,double c,double s,double*v){
 double J[150],x=0,y=0,z=0;
 mj_jac(m,d,J,NULL,pos,body);
 for(int i=0;i<50;i++){
   x+=J[i]*d->qvel[i];y+=J[i+50]*d->qvel[i];z+=J[i+100]*d->qvel[i];
 }
 v[0]=c*x-s*z;v[1]=s*x+c*z;v[2]=y;
}
static void tactile(const mjModel*m,const mjData*d,Reflex*r,int tips){
 for(int k=0;k<2;k++){
  Foot* a=r->a+k;memset(a,0,sizeof(*a));a->h=height(m,d,k);a->geom=-1;
  if(tips){
   double fit[3];
   int id=22+8*k;double pt[3];
   memcpy(pt,d->geom_xpos+3*id,24);pt[1]-=.016;
   a->heel=pt[1]-d->geom_xpos[1];
   point4(m,d,16+k*4,pt,r->cs,r->sn,fit);a->hx=fit[0];a->hz=fit[1];a->hy=fit[2];
   id+=3;const double*rot=d->geom_xmat+id*9;
   for(int i=0;i<3;i++)pt[i]=d->geom_xpos[id*3+i]+.027*rot[3*i+2]-.02*rot[3*i+1];
   a->toe=pt[1]-d->geom_xpos[1];
   point4(m,d,17+k*4,pt,r->cs,r->sn,fit);a->tx=fit[0];a->tz=fit[1];a->ty=fit[2];
  }
 }
 for(int i=0;i<d->ncon;i++){
  const mjContact*pt=d->contact+i;
  if(pt->geom[0]&&pt->geom[1])continue;
  int g=pt->geom[0]+pt->geom[1],bb=m->geom_bodyid[g];
  int j=bb==16||bb==17?0:(bb==20||bb==21?1:-1);
  if(j<0)continue;
  double force[6];mj_contactForce(m,d,i,force);
  double w=max2(force[0],0.);
  Foot*a=r->a+j;
  a->n+=w;if(w<1.)continue;
  double v[3];point4(m,d,bb,pt->pos,r->cs,r->sn,v);
  double sl=norm4(v[0],v[1]);
  if(sl>a->slip){a->slip=sl;a->sx=v[0];a->sz=v[1];a->vy=v[2];a->geom=g-8*j;a->force=w;}
 }
 for(int k=0;k<2;k++){
  Foot*a=r->a+k;
  if(a->n>=5.){
   r->air[k]=0;r->stance[k]++;
   r->slipI[k]+=a->slip*.005;r->peakI[k]=max2(r->peakI[k],a->slip);
  }else{
   r->stance[k]=0;r->air[k]++;
   if(r->air[k]>=4.)r->slipI[k]=r->peakI[k]=0.;
  }
 }
}
static void signal4(const mjModel*m,const mjData*d,Pair*p,const double*cmd,int k,int tips){
 const Micro*a=&p->l3;
 Reflex*r=&p->r;
 r->k=k;r->fast=a->run;r->phase=a->swing+.25*k/max2(1.,a->p.span);
 r->speed=a->velocity;r->delta=a->p.v1-a->p.v0;
 r->omega=a->p.fast;r->lead=a->ref[0];r->head=a->p.heading+(k*.005-.02)*r->omega;
 r->cs=cos(r->head);r->sn=sin(r->head);
 r->oldId=r->id;r->id=p->branch(a);
 r->slow=!a->run || (r->id>=65&&r->id<=73);
 if(r->phase<r->prevZ-.25||r->oldId!=r->id){r->edge=1;r->age=0;r->previous=r->oldId;}else{r->edge=0;r->age++;}
 r->prevZ=r->phase;
 r->v=rz(r->cs,r->sn,d->qvel);r->vside=rx(r->cs,r->sn,d->qvel);
 if(r->speed>1.79){r->runAge+=.005;r->hiLevel=max2(r->hiLevel,r->speed);}
 else if(r->speed<1.3){r->runAge=0;r->hiLevel=0.;r->turnWas=0.;r->maxRate=0.;r->turnSign=0;r->curveAge=100.;}
 r->curveAge+=.005;
 if(r->speed>1.72 && fabs(cmd[1])>.0001){
  if(!r->turnSign)r->turnSign=cmd[1]>0.?1:-1;
  r->curveAge=0.;r->maxRate=max2(r->maxRate,fabs(cmd[1]));r->turnWas+=.005*fabs(cmd[1]);
 }
 if(r->speed>.02)r->seen=1;
 tactile(m,d,r,tips);
}
static void log4(const Reflex*r,double*z){
 const Foot*a=r->a,*b=a+1;
 double q[NF4]={r->id,r->phase,r->lead,r->speed,r->delta,r->omega,r->fast,r->v,r->vside,r->k,
  a->n,b->n,a->slip,b->slip,a->sx,b->sx,a->sz,b->sz,a->vy,b->vy,
  a->h,b->h,a->heel,b->heel,a->toe,b->toe,a->hz,b->hz,a->hy,b->hy,
  a->tz,b->tz,a->ty,b->ty,a->hx,b->hx,a->tx,b->tx,a->geom,b->geom,
  r->slipI[0],r->slipI[1],r->stance[0],r->stance[1],r->air[0],r->air[1],r->age,r->runAge,
  r->turnSign,r->turnWas,r->maxRate,r->curveAge,r->previous,r->hiLevel,r->slow,r->head,
  r->rms[0],r->rms[1],r->rms[2],r->rms[3],r->rms[4],r->rms[5],r->rms[6],r->rms[7]};
 for(int i=0;i<14;i++)q[64+i]=r->proposed[i+30];
 for(int i=0;i<10;i++)q[78+i]=r->sensor[i];
 memcpy(z,q,sizeof(q));
}
