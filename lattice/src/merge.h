// The only 44-channel output is formed at the owner (L3 interface). L4 can only propose local deltas.
static void combine4(const Box*b,const mjData*d,Reflex*r,const double*base,double*out){
 const double *last=d->ctrl,*old=r->actual[r->k];double goal[44],bounded[44];
 int override=0;
 for(int j=0;j<44;j++){
    double u=base[j],hint=r->proposed[j];
    double local=clip(hint,-.024,.024);
    double rate=r->slow?.05:.01249999;
    if(local!=0.){
     u=clip(u+local,last[j]-rate,last[j]+rate);
     u=clip(u,b->lo[j],b->hi[j]);
    }
    if(fabs(u-old[j])>.050000045 || local!=0.){
      u=clip(u,old[j]-.04999996,old[j]+.04999996);
    }
    goal[j]=u;if(u!=base[j])override=1;
 }
 if(override){
   control(b,last,goal,bounded);
   for(int j=0;j<44;j++)out[j]=goal[j]!=base[j]?bounded[j]:base[j];
 }else memcpy(out,base,352);
 memcpy(r->actual[r->k],out,352);
 double norm=0.;
 for(int j=0;j<44;j++){
  r->lag[j]=out[j]-base[j];
  norm=max2(norm,fabs(r->lag[j]));
 }
 if(norm>0.)r->exposed++;
 r->rms[0]=norm;
}
API void paired(const mjModel*m,mjData*d,Pair*p,const Box*b,const double*P,const float*w,const double*cmd,float*obs,float*mu,double*ctrl,double*l2){
 double base[44];
 int k=p->l3.k;
 p->actor(m,d,&p->l3,b,P,w,cmd,obs,mu,base,l2);
 Reflex*r=&p->r;
 if(p->weights && p->weights[18800])mj_subtreeVel(m,d);
 signal4(m,d,p,cmd,k,1);
 memset(r->proposed,0,sizeof(r->proposed));
 memset(r->rms,0,sizeof(r->rms));
 if(p->weights)response4(m,d,b,r,p->weights,p->memory,cmd,base,r->proposed);
 combine4(b,d,r,base,ctrl);
 if(p->trace)log4(r,p->trace+p->stride*r->calls);
 for(int h=0;h<2;h++)r->pforce[h]=r->a[h].n;
 r->calls++;
}
API int usecount(const Pair*p){return p->r.exposed;}
