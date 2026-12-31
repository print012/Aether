// Active unloading of the departing foot. Triggered by rising pace with the forefoot near the floor.
static void release4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!w[0]||r->fast||!r->seen||cmd[0]<.05)return;
 const double v0=r->speed-.5*r->delta,v1=v0+r->delta;
 int side=r->lead<0;const Foot*f=&r->a[side];
 double ph=r->phase;
 if(v0>.56||v1<.51||r->delta<.051||ph>.34)return;
 double R=band4(ph,w[1],w[2],w[3]);
 double h=raise4((w[4]-f->h*1000.)/w[5]);
 double L=raise4(1.-f->n/390.);
 double s=R*h*(w[6]*L+1.-w[6]);
 r->sensor[2]=s;
 for(int k=0;k<7;k++)u[30+7*side+k]+=w[10+k]*s;
}
