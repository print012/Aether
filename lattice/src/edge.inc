// Pre-contact alignment. Heel plane angle, cross-foot offset and approach velocity provide local feedback.
static void edge4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!r->fast||r->speed<1.73)return;
 int side=r->lead>=0,sign=1-side*2,k=21+8*side;
 const double*R=d->geom_xmat+9*k,*sz=m->geom_size+3*k;
 double h=d->geom_xpos[3*k+1]-d->geom_xpos[1]-fabs(R[4])*sz[1]-fabs(R[5])*sz[2];
 double off=R[3]*sign*sz[0];
 r->sensor[1]=h*1000;r->sensor[2]=off*1000;
 if(!w[0])return;
 int band=r->speed<1.84?0:r->speed<1.88?1:r->speed<1.925?2:r->speed<1.98?3:r->speed<2.03?4:r->speed<2.08?5:6;
 const double*f=w+16+band*512;
 if(!f[0]||fabs(r->delta)>.01||r->runAge<f[1])return;
 if(f[2]==1.&&r->maxRate>.00001)return;
 if(f[2]==2.&&r->maxRate<.00001)return;
 const Foot*a=&r->a[side];double ph=r->phase;
 double env=band4(ph,.02,.63,.085);
 if(f[3]>0.)env*=min2(1.,r->aux[11]*f[3]);
 if(f[4]>0.){
    double sx=fabs(r->aux[14]),sz=fabs(r->aux[15]);
    double lateral=smooth((sx-.035)/(f[4]*sz+.06));
    env*=lateral;
 }
 if(env<=0.)return;
 double bias=clip(a->hx*sign*5.,-2.,2.);
 double gain[8]={1.,clip(-off*800.,-2.,2.),bias,sym4(a->hy*1.4),sym4(a->hz-.35),raise4(a->n/570.),sym4((h-.005)*47.),sym4((a->h-.005)*72.)};
 double pos=clip((ph-.025)*14.,0.,8.99999);int j=(int)pos;
 double t=pos-j;
 for(int z=0;z<6;z++){
  double y=0.;
  for(int i=0;i<8;i++){
   const double*v=f+16+60*i+z;
   y+=gain[i]*((1.-t)*v[j*6]+t*v[j*6+6]);
  }
  u[30+7*side+z]+=env*y;
 }
}
