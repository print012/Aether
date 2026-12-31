// Short-term pressure feedback for deceleration: smooth a commanded impulse and recruit support muscles.
static void brake4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!w[0]||cmd[0]>.019||!r->seen||r->fast)return;
 double v0=r->speed-.5*r->delta,v1=v0+r->delta;
 if(v0<.495 || v1<.05)return;
 int stage=r->delta<-.19?1:0;
 int k=r->k;
 double gate=smooth((v0-.495)/.06);
 double ph=clip(r->phase,0.,1.);
 const double*fn=w+4+stage*400;
 int side=r->lead<0;
 if(!k){
  for(int j=30;j<44;j++)r->keep[j]=base[j]-d->ctrl[j];
 }
 for(int l=0;l<2;l++){
  int i=side^l,z=30+7*i;
  const Foot*x=&r->a[i];
  double n=raise4(x->n/440.),hot=sym4(x->sz*8.),active=smooth((x->n-5.)/180.);
  double f[7]={1.,n,hot,active,sym4(x->vy*6.),sym4((v0-.69)*15.),sym4((x->h+.001)*500.)};
  double blend=clip(fn[l]+fn[2+l]*n+fn[4+l]*hot,0.,1.);
  double q=ph*8;int j=(int)q;double t=q-j;
  for(int h=0;h<7;h++){
   double value=-.25*(3-k)*blend*r->keep[z+h];
   const double*nn=fn+8+182*l;
   const double*y=nn+7*j;
   double response=(1.-t)*y[h]+t*y[7+h];
   double amount=(.25+.75*active);
   for(int z0=1;z0<7;z0++)response+=f[z0]*nn[70+7*z0+h];
   value+=amount*response;
   u[z+h]+=gate*value;
  }
  r->rms[2]=max2(r->rms[2],blend);r->sensor[1]=stage+.1;
 }
}
