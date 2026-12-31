from buildhour import *
from reduce import *
def get_sizes():
 d=np.load('tmp/calib.npz')
 size=np.zeros(131,'i');offs=np.zeros_like(size)
 ptr=0
 for i in IDS:
  a=d[str(i)];assert np.max(abs(a[:,0]-np.arange(len(a))/len(a)))<1e-6
  offs[i]=ptr;size[i]=len(a);ptr+=len(a)
 dump('phase.json',dict(n=ptr,sizes=size,offset=offs))
 return size,offs,ptr
def core():
 s=src()
 s=s.replace('old+31149841','old+BASESEA+143552').replace('weights+16712785','weights+BASESEA+1920')
 s=s.replace('w+BASEW+2*BINS*STRIDE+80*32*143*44','w+BASESEA')
 s=s.replace('w+3200+64*8*44+71*32*143*44+3*32*44','w+3200+64*8*44+3*32*44')
 s=s.replace('w+NEWVEC+3200+64*8*44+71*CENTRES*UNIT+3*CENTRES*44+960','w+BASESEA+3200+64*8*44+3*CENTRES*44+960')
 s=s.replace('w+NEWVEC+3200+64*8*44+71*CENTRES*UNIT','w+BASESEA+3200+64*8*44')
 s=s.replace('w+NEWVEC+3200:w+','w+BASESEA+3200:w+')
 a=s.index('    int offset=(id>=44');b=s.index('    double denom=',a)
 s=s[:a]+s[b:]
 s=s.replace('        const float *u=base+h*UNIT;','')
 a=s.index('        for(int k=0;k<FTR;k++){',s.index('static void surge('));b=s.index('    double want[44];',a)
 s=s[:a]+'''    }
    for(int j=0;j<44;j++)y[j]/=denom;
    denom=1.;
    FEEDBACK
'''+s[b:]
 a=s.index('API int msize(');b=s.index('API void start_micro',a)
 s=s[:a]+'''API int msize(int j){const int z[]={sizeof(Micro),MC,MH,MZ,MO,MA,32,WEIGHT_COUNT,MW,OLDW};return z[j];}
'''+s[b:]
 return s
def generate():
 sizes,off,n=get_sizes();s=core()
 makearr=lambda a:','.join(map(str,a))
 proto=f'''#define BASESEA {BASE}
#define WEIGHT_COUNT {BASE+TAIL+n*UNIT}
static const int knots[131]={{{makearr(sizes)}}}, start[131]={{{makearr(off)}}};
'''
 loop='''int nn=knots[id];double x=ph*nn;int t=(int)floor(x+.5);
    if(t>=nn)t=loop?0:nn-1;
    const float *m=w+BASESEA+143728+(start[id]+t)*UNIT;
    for(int k=0;k<FTR;k++)for(int j=0;j<44;j++)y[j]+=f[k]*m[k*44+j];'''
 s=proto+s.replace('FEEDBACK',loop)
 print(compile_dll('probephase',s))
if __name__=='__main__':generate()
