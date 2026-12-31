from tensor import *
from makephase import core
from buildhour import compile_dll
import re
# Deployment: sparse unpacked low-speed prefix and steering terms. No recovery of full gain matrices.
def compress(a):
 nz=np.flatnonzero(a!=0);spans=np.split(nz,np.flatnonzero(np.diff(nz)>2)+1)
 header=np.array([(z[0],z[-1]-z[0]+1)for z in spans],dtype=np.int32)
 packed=np.concatenate([a[i:i+n]for i,n in header])
 return header,packed
def scatter(z):
 a=np.zeros(BASE+TAIL,'f');i=0
 for k,m in z['spans']:
  a[k:k+m]=z['values'][i:i+m];i+=m
 assert i==len(z['values'])
 return a
def serial(z):
 a,b=compress(z['aux']);out={k:v for k,v in z.items()if k!='aux'}
 out.update(spans=a,values=b)
 return out
def readparts(path):
 with np.load(path,allow_pickle=False)as f:z=dict(f)
 z['aux']=scatter(z);del z['spans'],z['values']
 return z
def ready(z):
 a=reinstate(z)
 Q=z['Q'];p=z['P']
 if 'RBF'in z:
  t=[];j=0
  for i in IDS:
   M=rbf(i,np.arange(PH['sizes'][i])/PH['sizes'][i],p)
   t.append(M@Q[j:j+num(i)]);j+=num(i)
  Q=np.vstack(t).astype('f')
 blocks=[a,z['mu'],z['Y'],Q]
 if 'Lin'in z:blocks.extend([z['Lin'],z['Lout']])
 blocks.append(z['B'])
 return np.concatenate([t.ravel()for t in blocks]).astype('f'),p
def actor(z):
 rank,ni,no=z['B'].shape
 assert ni<=142 and no<=44
 tensor='Lin'in z
 n=PH['n'];params=len(ready(z)[0])
 intro=f"""// Lattice. A shared state-feedback dictionary with continuous phase interpolation.
// The inference function receives no example number, future command or trajectory.
#define BASESEA {BASE}
#define WEIGHT_COUNT {params}
#define SHR {rank}
#define NI_R {ni}
#define NO_R {no}
#define TENSOR {int(tensor)}
#define PHASES {n}
static const int knots[131]={{{','.join(map(str,PH['sizes']))}}};
static const int start[131]={{{','.join(map(str,PH['offset']))}}};
"""
 body="""const float *mean=w+BASESEA+143728;
    const float *bias=mean+142*44;
    const float *codes=bias+PHASES*44;
    const float *basis=codes+PHASES*SHR;
    double proj[142]={0},delta[44]={0};
    const double *vproj=f;
#if TENSOR
    const float *lin=basis,*lout=lin+142*NI_R;
    basis=lout+NO_R*44;
    for(int k=0;k<142;k++)for(int j=0;j<NI_R;j++)proj[j]+=lin[k*NI_R+j]*f[k];
    vproj=proj;
#endif
    // Two nonzero triangular activations on the phase axis.
    int nn=knots[id];double x=ph*nn;int left=(int)floor(x);double t=x-left;
    if(left>=nn){left=nn-1;t=loop?1.:0.;}
    int il=start[id]+left,ir=(left+1==nn)?(loop?start[id]:il):(il+1);
    for(int j=0;j<44;j++)y[j]+=(1.-t)*bias[il*44+j]+t*bias[ir*44+j];
    for(int k=0;k<142;k++)for(int j=0;j<44;j++)y[j]+=mean[k*44+j]*f[k];
    for(int a=0;a<SHR;a++){
        double g=(1.-t)*codes[il*SHR+a]+t*codes[ir*SHR+a];
        const float *m=basis+a*NI_R*NO_R;
        double mid[NO_R]={0};
        for(int k=0;k<NI_R;k++){
            double u=vproj[k];
            for(int j=0;j<NO_R;j++)mid[j]+=u*m[NO_R*k+j];
        }
        for(int j=0;j<NO_R;j++)delta[j]+=g*mid[j];
    }
#if TENSOR
    for(int k=0;k<NO_R;k++)for(int j=0;j<44;j++)y[j]+=lout[k*44+j]*delta[k];
#else
    for(int j=0;j<44;j++)y[j]+=delta[j];
#endif"""
 s=core().replace('FEEDBACK',body)
 return intro+s
def create(z,tag,code=None,build=True):
 fn='actor'+tag
 zf=serial(z)
 out=D/'models'/(tag+'.npz')
 np.savez(out,**zf)
 assert all(np.array_equal(a,b)for a,b in zip(ready(z),ready(readparts(out))))
 t=actor(z)if code is None else code
 dll=compile_dll(fn,t)if build else None
 info=dict(tag=tag,src=fn+'.c',weight='models/'+tag+'.npz',parameters=param(z),stored=sum(v.size for v in zf.values()),runtimeFloats=len(ready(z)[0]),bytes=out.stat().st_size,sha=sha(out),sourceSHA=sha(fn+'.c'),controller=dll.relative_to(D).as_posix(),dllSHA=sha(dll),architecture=[int(t) for t in z['B'].shape],utc=time.time())
 print(info,flush=True);dump('models/'+tag+'.json',info)
 return info
def load(tag):
 v=read(D/'models'/(tag+'.json'))
 assert sha(D/v['weight'])==v['sha'] and sha(D/v['src'])==v['sourceSHA'] and sha(D/v['controller'])==v['dllSHA']
 return Policy(D/v['weight'],D/v['controller'],params=ready(readparts(D/v['weight'])))
def proto(name):
 if name.startswith('blend'):z=version(int(name[5:]))
 else:z=getz(name);z['aux']=prune(z['aux'])
 return z
if __name__=='__main__':
 code,name=sys.argv[1:3]
 z=proto(code);create(z,name)
 if 'test'in sys.argv:
  policy=load(name)
  deep(policy,suite(),name,threads=12)
