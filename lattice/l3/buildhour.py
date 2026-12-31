from base import *
import subprocess
def compile_dll(name,text):
 inc=Path(mj.__file__).parent/'include'
 path=D/(name+'.c')
 if not path.exists() or path.read_text(encoding='utf8')!=text:path.write_text(text,encoding='utf8')
 implib=D/'cache/mujoco.lib'
 out=D/'cache'/(name+'_'+sha(path)[:16]+'.dll')
 if out.is_file():return out
 env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(D/'cache/global'),ZIG_LOCAL_CACHE_DIR=str(D/'cache/local'))
 if not implib.exists():subprocess.run([str(ZIG),'dlltool','-m','i386:x86-64','-d','cache/mujoco.def','-l',str(implib)],check=True,cwd=D,env=env)
 subprocess.run([str(ZIG),'cc','-O3','-ffp-contract=off','-march=native','-std=c11','-I'+str(inc),'-shared',str(path),str(implib),'-o',str(out)],check=True,cwd=D,env=env)
 return out
def lib(name):
 return D/'cache'/(name+'_'+sha(D/(name+'.c'))[:16]+'.dll')
def src():return (H/'actorShelter.c').read_text(encoding='utf-8-sig')
def gemlib():
 h=hashlib.sha256((G/'src/actorCompact.c').read_bytes()+(G/'src/compact_obs.h').read_bytes()).hexdigest()
 p=G/'cache'/('actorCompact_'+h[:16]+'.dll');assert p.is_file()
 return p
def drive():
 s=src()
 s=s.replace('double f[FTR],y[44]={0};','double f[FTR],y[44]={0};')
 s=s.replace('    control(b,d->ctrl,want,ctrl);\n}\nAPI int msize','    control(b,d->ctrl,want,ctrl);\n}\nAPI int msize')
 return s+'''
API int sample(const mjModel*m,mjData*d,const Box*b,const double*P,const float*w,int first,const double*c,int n,float*out,int*hit){
    Micro ss;start_micro(&ss,first);
    float obs[MC*2],mu[MA]; double u[44],l[16]; int nrows=0;
    for(int t=0;t<n;t++){
        fast_decide(m,d,&ss,b,P,w,c+2*(t/4),obs,mu,u,l);
        int id=newbranch(&ss),valid=id>=0 && P[id>=91?270+(id-91):64+id]!=0.;
        if(valid && (!(id>=65&&id<=73)||!(t%4))){
            if((int)obs[144]!=id)return -99999;
            memcpy(out+nrows*146,obs,145*4);out[nrows*146+145]=ss.p.fromHold; nrows++;
        }
        hit[valid?id:(ss.run?140:141)]++;
        memcpy(d->ctrl,u,sizeof(u));mj_step(m,d);
        if(d->qpos[1]<.55||d->xmat[13]<=.906307787||d->xmat[31]<=.906307787)break;
    }
    return nrows;
}
'''
if __name__=='__main__':
 print('Gemini',gemlib());print('probe',compile_dll('sampler',drive()))
