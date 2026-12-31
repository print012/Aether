// Touchdown feedback based on incoming heel speed, lateral drift, and preceding speed change.
// A recurrent state retains the last change of pace. No stored sequence or desired posture.
static void land4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 double x=r->speed,ph=r->phase;
 if(ph<.001){r->ridge[1]=r->ridge[0];r->ridge[0]=r->delta;r->ridge[2]=r->v;}
 if(!w[0]||!r->fast||x<1.76||ph>.7||r->maxRate>.00001)return;
 if(x<w[1] || x>w[2]||fabs(r->delta)>.012)return;
 if(w[3]>.5&&r->ridge[1]<.02)return;
 int i=r->lead>=0,sgn=1-i*2;
 const Foot*a=r->a+i;
 if(a->n>110.)return;
 double gain=band4(ph,w[4],w[5],w[6]);
 if(gain<=0)return;
 double h=a->h*1000.,z=a->hz,v=a->hy,vx=a->hx*sgn;
 double dx=clip((r->ridge[2]-x)*16.,-1.,1.);
 double s0=raise4((w[7]-h)/4.);
 double s1=raise4((z-.05)*2.);
 double val=gain*s0*s1;
 int offset=30+7*i;
 double phi=clip((ph-w[4])/(w[5]-w[4])*5.,0.,4.99999);
 int j=(int)phi;double t=phi-j;
 double g[5]={sym4(z-1.),sym4(v*2.),sym4(vx*6.),sym4((h-8.)*.1),dx};
 for(int k=0;k<7;k++){
  const double *f=w+16+k;
  double a=(1.-t)*f[7*j]+t*f[7*(j+1)];
  for(int q=0;q<5;q++)a+=g[q]*f[42+7*q];
  u[offset+k]+=val*a;
 }
 r->sensor[3]=val;
}
