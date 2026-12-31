// Local stance and swing stabilization. Bilateral tying, continuous sensory bases, no route identifiers.
static void curve4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!r->fast||r->speed<1.75||r->turnWas<=.000001)return;
 double s=r->speed,x=clip(12*r->phase,0.,11.99999);
 int j=(int)x;double t=x-j;
 double speed0=s-.5*r->delta;
 int bank= fabs(r->delta)>.01 ? (r->delta>=0?7:speed0<1.925?6:speed0<1.98?5:speed0<2.03?4:3):
  (s>2.030?0:s>1.977?1:s>1.93?2:s<1.84?8:s<1.88?9:10);
 const double*p=w+bank*1024;
 if(!p[0])return;
 double yaw=r->omega,rate=cmd[1]-yaw;
 double mask=smooth(r->maxRate/p[1]);
 double delta=clip((r->v-s)/.25,-1.,1.);
 double ph=r->phase;
 int sw=r->lead<0;
 int sign=1-2*sw;
 double lateral=sym4((sign*r->vside-.19*cos(PI*ph))/.22);
 double a=sign*yaw/.19,da=sign*rate/.16;
 double ab=clip(fabs(a)+fabs(da)*.4,.0,1.4);
 double foot=clip(r->a[sw].h*170.,-1.,1.);
 double weight=raise4(r->a[sw].n/800.);
 double ft=clip((r->a[1-sw].hy+.56)*1.1,-1.,1.);
 if(p[2]>0.){
    mask*=clip(ab*p[2]+p[3],.0,1.);
 }
 if(p[4]>0.)mask*=smooth((r->maxRate-p[4])/.06);
 double carry=clip(1.-r->curveAge*1.25,0.,1.);
 double g[5]={mask,mask*a,mask*da,mask*ab,mask*carry};
 for(int z=0;z<2;z++){
   int side=z^sw,offset=30+side*7;
   const Foot*f=r->a+side;
   // Direct proprioceptive gain. Contact corrections are gated by current load and lift.
   double sigma=clip(.25+.35*raise4(f->n/620.)+.4*raise4((.016-f->h)*50.),.15,1.);
   double gain=1.-p[5]+p[5]*sigma;
   const double*k=p+16+7*z+14*j;
   double v[5]={delta,lateral,foot,weight,ft};
   for(int h=0;h<7;h++){
    const double*row=k+h;
    double dv=0.;
    for(int i=0;i<5;i++){
     dv+=g[i]*((1.-t)*row[182*i]+t*row[182*i+14]);
     dv+=mask*v[i]*p[926+14*i+7*z+h];
    }
    u[offset+h]+=gain*dv;
   }
 }
 r->sensor[4]=mask;
}
