#include "lift.inc"
#include "brake.inc"
#include "release.inc"
#include "land.inc"
#include "curve.inc"
#include "push.inc"
#include "friction.inc"
#include "cushion.inc"
#include "balance.inc"
#include "recovery.inc"
#include "edge.inc"
#include "thrust.inc"
static void response4(const mjModel*m,const mjData*d,const Box*b,Reflex*r,const double*w,const double*memory,const double*cmd,const double*base,double*u){
 lift4(r,d,w+0,u);
 brake4(r,d,w+128,u,cmd,base,m,b,memory);
 release4(r,d,w+1024,u,cmd,base,m,b,memory);
 land4(r,d,w+1152,u,cmd,base,m,b,memory);
 curve4(r,d,w+2048,u,cmd,base,m,b,memory);
 push4(r,d,w+1400,u,cmd,base,m,b,memory);
 friction4(r,d,w+13500,u,cmd,base,m,b,memory);
 cushion4(r,d,w+14500,u,cmd,base,m,b,memory);
 balance4(r,d,w+18800,u,cmd,base,m,b,memory);
 recovery4(r,d,w+19000,u,cmd,base,m,b,memory);
 edge4(r,d,w+20600,u,cmd,base,m,b,memory);
 thrust4(r,d,w+25000,u,cmd,base,m,b,memory);
}
