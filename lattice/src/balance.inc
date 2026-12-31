// Vestibular estimate using the change in whole-body linear momentum and *previous* measured ground reaction.
// Only horizontal components are used. Delayed two substeps, with no access to simulator disturbance inputs.
static void balance4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 if(!w[0])return;
 double*buf=r->aux;
 double force[3]={0};
 if(r->fast){
  for(int j=0;j<d->ncon;j++){
   const mjContact*pt=d->contact+j;
   if(pt->geom[0]&&pt->geom[1])continue;
   double fn[6];mj_contactForce(m,d,j,fn);
   for(int i=0;i<3;i++){
    double ft=pt->frame[i]*fn[0]+pt->frame[3+i]*fn[1]+pt->frame[6+i]*fn[2];
    force[i]+=pt->geom[0]?-ft:ft;
   }
  }
  // Read the velocity of the actually integrated previous configuration, computed from its body spatial velocities.
  const double *com=d->subtree_linvel+3;
  for(int j=0;j<2;j++){
   int i=j*2;
   double v=com[i];
   double impulse=(v-buf[j])*m->body_subtreemass[1]-.005*buf[2+j];
   buf[4+j]=buf[6]?impulse:0.;
   buf[j]=v;buf[2+j]=force[i];
   r->sensor[8+j]=buf[4+j];
  }
  buf[6]=1.;
 }else{buf[6]=0.;return;}
}
