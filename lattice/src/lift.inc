// Protective swing response. Shared by the two legs. Previous integrated pressure and delayed distal velocities only.
static void lift4(Reflex*r,const mjData*d,const double*w,double*u){
 if(!w[0]||r->speed<1.65||!r->fast||r->maxRate<.00001)return;
 int side=r->lead<0;
 int z=30+side*7;
 const Foot*x=&r->a[side];
 double phase=r->phase;
 double xh=x->h*1000.;
 double sensor=raise4((x->tz-.5)*2.);
 double mask=raise4((w[3]-xh)/w[4])*raise4((20.-x->n)*.05);
 double a=band4(phase,w[1],w[2],w[5])*sensor*mask;
 double urgency=1.;
 if(w[6])urgency=raise4((w[6]-xh-1000.*x->ty*w[7])/w[8]);
 double v=a*urgency;
 r->sensor[0]=v;
 for(int i=0;i<7;i++)u[z+i]+=v*w[10+i];
}
