// A tactile unit: reduce relative tangential velocity by recruiting hip, knee and ankle as a chain.
// A single shared filter. No desired contact time and no information from the evaluator.
static void friction4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!w[0])return;
 double v0=r->speed-.5*r->delta;
 for(int foot=0;foot<2;foot++){
  const Foot*a=r->a+foot;
  int z=30+foot*7,sign=1-2*foot;
  double sx=sign*a->sx,sz=a->sz;
  int group;
  if(!r->fast){
   if(v0<.50||r->speed>.95||cmd[0]<.02)continue;
   if(r->delta>.035)group=0;
   else if(r->delta<-.03)group=1;
   else group=2;
  }
  else {
   if(r->turnWas<.0001||r->speed<1.76)continue;
   group=3;
  }
  const double*p=w+16+64*group;
  if(!p[0])continue;
  if(p[10]>0. && v0<p[10])continue;
  if(p[11]>0. && v0>p[11])continue;
  const double gate=raise4((a->slip-p[1])*p[2])*raise4((a->n-p[3])/max2(1.,p[4]));
  double g=gate;
  if(p[5]>0.)g*=smooth((p[5]-r->phase)/.06);
  if(p[6]>0.)g*=smooth((r->phase-p[6])/.04);
  if(p[7]>0.)g*=smooth((p[7]-r->stance[foot])/4.);
  if(p[8]>0. && r->lead*sign>0)g=0;
  if(p[9]>0. && r->lead*sign<0)g=0;
  if(g<=0.)continue;
  double vals[6]={sym4(sz*5.),sym4(sx*6.),sym4(a->vy*6.),sym4(a->tz*3.),sym4((a->n-r->pforce[foot])*.007),1.};
  for(int j=0;j<7;j++){
    double y=0.;for(int k=0;k<6;k++)y+=p[12+7*k+j]*vals[k];
    u[z+j]+=g*y;
  }
  r->sensor[6]=g;
 }
}
