from common import *
import subprocess
def build(name='sim',force=False):
    root=pathlib.Path(mj.__file__).parent
    zig=str(OLD/'deps/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(D/'cache/global'),ZIG_LOCAL_CACHE_DIR=str(D/'cache/local'),TEMP=str(D/'cache'),TMP=str(D/'cache'))
    out=D/'cache'/f'{name}_{sha(D/(name+".c"))[:16]}.dll'
    implib='cache/mujoco_'+sha(D/'mujoco.def')[:10]+'.lib'
    if force or not out.exists():
        if not (D/implib).exists():
            subprocess.run([zig,'dlltool','-m','i386:x86-64','-d','mujoco.def','-l',implib],cwd=D,env=env,check=True)
        cmd=[zig,'cc','-O3','-ffp-contract=off','-march=native','-std=c11','-I'+str(root/'include'),'-shared',name+'.c',implib,'-o',str(out)]
        print('build',cmd,flush=True)
        subprocess.run(cmd,cwd=D,env=env,check=True)
    return out
if __name__=='__main__':print(build(sys.argv[1] if len(sys.argv)>1 else 'sim',True))

