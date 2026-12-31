// Cyclic, bilateral compliant feedback. Load, approach velocity, toe-off and knee stretch gain.
// A smooth pressure-basis readout shares the same weights between both legs.
static void cushion4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!w[0]||!r->fast||r->speed<1.73)return;
 double speed=r->speed,phase=r->phase;int i=r->lead<0;
 int band=speed<1.839?0:(speed>2.09?2:(speed>2.031&&speed<2.075?1:3));
 const double*f=w+16+band*768;
 if(!f[0])return;
 double m0=cmd[0]-speed;
 double active= (fabs(r->delta)<.012&&r->maxRate==0. && r->runAge>=f[1] && fabs(m0)<f[2]);
 if(!active){r->ridge[8]=0.;return;}
 if(f[3]>0.)r->ridge[8]=min2(1.,r->ridge[8]+f[3]);else r->ridge[8]=1.;
 double gain=r->ridge[8];
 for(int k=0;k<2;k++){
  int side=i^k,baseJ=30+7*side;
  double knee=d->qpos[7+baseJ+3],speedK=d->qvel[6+baseJ+3];
  Foot*x=r->a+side;
  double force=clip(x->n/900.,0.,1.4);
  double contact=smooth((.008-x->h)*75.);
  double incoming=raise4(-x->hy*1.55);
  double stretch=sym4((knee-.401)*4.7),motion=sym4(speedK*.39);
  double mobility=raise4(x->h*52.);
  double signal[5]={1.,force-.6,stretch,motion,incoming};
  double u0=clip((phase+k)*12.,0.,23.99999);int a=(int)u0;
  int a2=(a+1)%24;double t=u0-a;
  double envelope=(1.-f[4])+f[4]*clip(.42*contact+.40*incoming+.36*force+.52*mobility+.35*fabs(motion),0.,1.25);
  for(int j=0;j<5;j++){
   const double *g=f+16+j;
   double y=0.;
   for(int h=0;h<5;h++)y+=signal[h]*((1.-t)*g[120*h+5*a]+t*g[120*h+5*a2]);
   int joint=j==4?5:j==3?1:j==2?4:j==1?3:0;
   u[baseJ+joint]+=y*gain*envelope;
  }
 }
 r->sensor[7]=gain;
}
