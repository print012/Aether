from hardware4 import buildC
from core4 import *
def compile5():
 t=C3.read_text(encoding='utf-8-sig')
 def grab(a,b):
  start=t.index(a);return t[start:t.index(b,start)]
 # ABI of the frozen state is used solely to read completed cadence and the most recent real body observation.
 head=grab('#include <mujoco','#define NOBS')+grab('#define BW','// L2 consumes only')+grab('typedef struct {\n    State p;\n    double prevFast','static void sense_fast')
 p=(H/'pulse_step.c').read_text(encoding='utf-8-sig')
 out=head+'''
API void sample5(const mjModel*m,const mjData*d,const Micro*st,double*out){
'''+p[p.index('    const State*a=&st->p;'):p.index('return failed?-t:t;')]+'''}
API int size5(){return sizeof(Micro);}
'''
 lib=buildC('observer5',out);print(lib,flush=True)
 dump('docs/reader5.json',dict(path=str(lib.relative_to(D)),source=sha(lib.with_suffix('.c')),binary=sha(lib)))
if __name__=='__main__':compile5()
