"""Build local trial adapters. Neither control policy receives a schedule, next command, score or candidate."""
from core4 import *
def buildC(name,text):
 stamp=hashlib.sha256(text.encode()).hexdigest()[:16]
 out=D/'cache'/(name+'_'+stamp+'.dll');src=out.with_suffix('.c')
 if out.is_file():return out
 src.write_text(text,encoding='utf8')
 inc=Path(mj.__file__).parent/'include'
 subprocess.run([str(ZIG),'cc','-O3','-ffp-contract=off','-march=native','-std=c11','-I'+str(inc),'-shared',str(src),str(L/'cache/mujoco.lib'),'-o',str(out)],cwd=D,env=os.environ,check=True)
 return out
def outside():
 text=(L/'host.c').read_text(encoding='utf-8-sig')
 for a,b in [('int hint,int*ids){','int hint,int*ids,const double*wind){'),
  ('        if(cfg)', '        memset(d->xfrc_applied,0,m->nbody*6*sizeof(double));\n        if(cfg)'),
  ('        mj_step(m,d);','''        // Scheduled disturbance after the decision. Only the plant and meter receive the pulse.
        for(int q=0;q<3;q++){d->xfrc_applied[6+q]=.30*wind[t*3+q];d->xfrc_applied[18+q]=.70*wind[t*3+q];}
        memcpy(scratch->xfrc_applied,d->xfrc_applied,m->nbody*6*sizeof(double));
        mj_step(m,d);'''),('if(u[19]||u[4]','if(u[4]')]:
  assert text.count(a)==1;text=text.replace(a,b)
 # The no-external-actuation rule is replaced only by an exact schedule check for this separate arm.
 return text
def compile_extra():
 cfg={}
 for key,t in [('pressHost',outside()),('pressVerify',(H/'loadcheck.c').read_text(encoding='utf-8-sig'))]:
  p=buildC(key,t)
  cfg[key]={'path':str(p.relative_to(D)),'sha':sha(p),'source':sha(p.with_suffix('.c'))}
 dump('docs/force_binaries.json',cfg)
if __name__=='__main__':compile_extra()
