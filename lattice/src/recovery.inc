// Hip-to-ankle righting reflex. Horizontal load estimates are filtered before a response.
// Actuation has no access to a simulator force array, application time or experiment schedule.
static void recovery4(Reflex*r,const mjData*d,const double*w,double*u,const double*cmd,const double*base,const mjModel*m,const Box*b,const double*memory){
 double*f=r->aux;
 if(!w[0] || !r->fast || r->speed<1.777 || r->speed>1.845 || r->runAge<.68 || r->maxRate>.001){
   f[7]=f[8]=f[9]=f[10]=f[11]=f[12]=f[13]=0.;return;
 }
 for(int j=0;j<2;j++){
  double val=f[4+j];
  f[7+j]=.941*f[7+j]+val;
  f[9+j]=.795*f[9+j]+val;
 }
 double mag=norm4(f[7],f[8]);
 double act=smooth((mag-w[1])/w[2]);
 double now=max2(f[11]*w[3],act);
 if(act>.4 && mag>f[12]){
   f[12]=mag;f[13]=0.;f[14]=f[7];f[15]=f[8];f[16]=r->phase;f[17]=r->lead;
 }else{f[13]+=1.;f[12]*=.992;}
 f[11]=now;
 if(now<.008)return;
 double a=clip(f[13]/54.,0.,1.6);
 int sw=r->lead<0;
 for(int i=0;i<2;i++){
  int side=sw^i,z=30+7*side,sign=1-side*2;
  double pv=clip((r->phase+i)*12.,0.,23.99999);int j=(int)pv;
  double t=pv-j;
  const Foot*x=r->a+side;
  double fs=raise4(x->n/500.);
  double env=(1.-w[4])+w[4]*(.25+.45*fs+.47*raise4(-x->hy*1.9)+.31*raise4((.015-x->h)*60.));
  double av=sym4(f[7]*sign),dv=sym4(f[8]);
  double g[8]={av,dv,min2(1.,mag),sym4(f[9]*sign*2.),sym4(f[10]*2.),sym4(f[14]*sign)*(1.-.6*a),sym4(f[15])*(1.-.6*a),sym4(x->sx*sign*6.)*fs};
  const double*weights=w+16;
  for(int k=0;k<6;k++){
    double hint=0.;
    for(int h=0;h<8;h++){
      const double*y=weights+h*144+k;
      hint+=g[h]*((1.-t)*y[6*j]+t*y[6*((j+1)%24)]);
    }
    u[z+k]+=now*env*hint;
  }
 }
 r->sensor[0]=now;
}
