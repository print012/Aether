from core4 import *
def source(train):
 t=C3.read_text(encoding='utf-8-sig')
 def seg(a,b):return t[t.index(a):t.index(b,t.index(a))]
 head=seg('#include <mujoco','#define NOBS')+seg('#define BW','#define INDEX').split('static void contactSensor')[0]
 head+=seg('static void control(','// Shared compact')
 head+=seg('typedef struct {\n    State p;\n    double prevFast','static void sense_fast')
 if train:
  lab=(L/'lab.c').read_text(encoding='utf8')
  lab=lab[lab.index('#define NC 40'):lab.index('API int advance(')]
  lab=lab.replace('newbranch(s)','-1')
 else:lab=''
 def get(p):return (D/'src'/p).read_text(encoding='utf-8-sig')
 parts=get('policy.h')
 for f in (D/'src').glob('*.inc'):
  parts=parts.replace('#include "'+f.name+'"',get(f.name))
 return '\n'.join([head,get('reflex.h'),parts,get('merge.h'),lab,get('sandbox.h')if train else ''])
def compiled(train=True,build=True):
 import_lock()
 code=source(train)
 stamp=hashlib.sha256(code.encode()).hexdigest()[:16]
 name=('testbench_'if train else 'relay_')+stamp
 c=D/'cache'/(name+'.c')
 lib=D/'cache'/(name+'.dll')
 if not lib.exists():
  assert build,lib
  c.write_text(code,encoding='utf8')
  inc=Path(mj.__file__).parent/'include'
  subprocess.run([str(ZIG),'cc','-O3','-g0','-ffp-contract=off','-march=native','-std=c11','-I'+str(inc),'-shared',str(c),str(L/'cache/mujoco.lib'),'-o',str(lib)],cwd=D,env=os.environ,check=True)
 return lib
if __name__=='__main__':
 print(compiled(True));print(compiled(False))
