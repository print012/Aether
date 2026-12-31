// Offline research only. Optional dual clocks, small feature rows, physical snapshots, never linked to the deployed callback.
#define COL4 152
API int research(const mjModel*m,mjData*d,const mjData*src,Pair*state,const Pair*start,const Box*b,const double*P,const float*w,const double*cmd,int n,
 const double*weights,const double*memory,double*rows,int mode,mjData*tmp,int imode,const double*pulse){
   mj_copyData(d,m,src);*state=*start;
   state->weights=weights;state->memory=memory;state->trace=NULL;
   float obs[2048],mu[64]; double u[44],l[16],v[50];
   int sub=state->l3.k;
   for(int t=0;t<n;t++){
     const double*c=cmd+((sub+t)/4)*2;
     if(mode)memcpy(v,d->qvel,sizeof(v));
     paired(m,d,state,b,P,w,c,obs,mu,u,l);
     memcpy(d->ctrl,u,sizeof(u));
     if(pulse)for(int i=0;i<3;i++){
      d->xfrc_applied[6+i]=.30*pulse[3*t+i];d->xfrc_applied[18+i]=.70*pulse[3*t+i];
     }
     mj_step(m,d);
     if(mode){
       double *out=rows+t*COL4;
       if(monitor_step(m,d,v,&state->l3,out))return -t-1;
       Reflex*r=&state->r;out[0]=r->id;
       out[40]=out[8];out[41]=out[9];
       out[42]=out[10];out[43]=out[11];out[44]=out[18];
       if(mode>=2){
        tmp->time=d->time;memcpy(tmp->xfrc_applied,d->xfrc_applied,6*m->nbody*8);
        memcpy(tmp->qpos,d->qpos,51*8);memcpy(tmp->qvel,d->qvel,50*8);
        memcpy(tmp->ctrl,d->ctrl,44*8);memcpy(tmp->qacc_warmstart,d->qacc_warmstart,50*8);
        mj_forward(m,tmp);
        double rr[NC];
        if(monitor_step(m,tmp,tmp->qvel,&state->l3,rr))return -t-1;
        if(max2(rr[10],rr[11])>max2(max2(out[10],out[11]),max2(out[12],out[13]))){
            for(int j=33;j<=36;j++)out[j]=rr[j];
        }
        for(int i=0;i<2;i++){
         out[40+i]=rr[8+i];out[42+i]=rr[10+i];out[10+i]=max2(out[10+i],rr[10+i]);
        }
        out[18]=rr[18];out[32]=max2(out[32],rr[32]);out[19]=max2(out[19],rr[19]);
        out[14]=rr[14];out[15]=rr[15];out[16]=rr[16];out[17]=rr[17];
        out[45]=mj_geomDistance(m,tmp,12,18,.05,NULL);out[46]=mj_geomDistance(m,tmp,16,26,.05,NULL);
        out[47]=min2(mj_geomDistance(m,tmp,13,18,.05,NULL),mj_geomDistance(m,tmp,17,26,.05,NULL));
        out[5]=rr[5];out[6]=rr[6];out[7]=rr[7];
       }else{out[45]=out[46]=out[47]=0.;}
       out[48]=state->l3.p.v0;out[49]=state->l3.p.v1;out[50]=c[0];out[51]=c[1];
       out[52]=state->l3.p.span;out[53]=state->l3.p.cycling;
       out[54]=state->l3.p.dist1;out[55]=state->l3.p.phase;
       out[56]=d->qpos[41];out[57]=d->qpos[48];out[58]=d->qvel[39];out[59]=d->qvel[46];
       out[60]=d->qvel[40];out[61]=d->qvel[47];out[62]=d->qpos[43];out[63]=d->qpos[50];
       log4(r,out+64);
       if(imode>0)memcpy(out+64,d->ctrl,44*8);
       if(imode>1)memcpy(out+108,d->qpos+7,44*8);
       if(imode==3)memcpy(out+64,r->aux,32*8);
     }
     if(d->qpos[1]<.55||d->xmat[13]<=.906307787||d->xmat[31]<=.906307787)return -t-1;
   }
   return n;
}
