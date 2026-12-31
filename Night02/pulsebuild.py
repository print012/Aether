from common import *
from build import build
def make(actor):
    code=(D/(actor+'.c')).read_text(encoding='utf-8-sig')+'\n'+(D/'pulse_step.c').read_text(encoding='utf-8-sig')
    key='pulse'+actor
    (D/(key+'.c')).write_text(code)
    build(key)
if __name__=='__main__':make(sys.argv[1])
