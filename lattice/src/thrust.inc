// Modulate push-off to follow a higher velocity request when ankle thrust is late.
// No phase reselection or new external request is generated.
static void thrust4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!r->fast||w[0]==0.)return;
 double s=r->speed,ph=r->phase;
 if(s>2.03||s<1.99||r->hiLevel>2.035||r->runAge<.88||r->maxRate>.005||fabs(r->delta)>.014){r->ridge[5]=0.;return;}
 double target=cmd[0];
 double g=clip((target-s-w[1])/w[2],0.,1.)*smooth((w[3]-target)/.022);
 r->ridge[5]+=w[4]*(g-r->ridge[5]);
 if(r->ridge[5]<.0004)return;
 int swing=r->lead<0;
 double f=clip(ph*10,0.,9.99999);
 int idx=(int)f;
 double t=f-idx;
 for(int k=0;k<2;k++){
  int side=swing^k;
  const Foot*x=r->a+side;
  double n=raise4(x->n/830.),sz=sym4(x->sz*5.),
   down=sym4(-x->hy*1.5),h=raise4(1.-x->h*54.);
  double act=r->ridge[5]*(w[5]+(1.-w[5])*(.7*n+.3*h));
  double f0[4]={n,sz,down,h};
  int offset=30+7*side;
  for(int j=0;j<7;j++){
   const double*u0=w+8+j+7*k;
   double y=(1.-t)*u0[14*idx]+t*u0[14*idx+14];
   for(int a=0;a<4;a++)y+=f0[a]*u0[154+14*a];
   u[offset+j]+=act*y;
  }
 }
 r->sensor[5]=r->ridge[5];
}
