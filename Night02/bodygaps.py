from common import *
from deploy import ptr
import ctypes as ct
from build import build
lib=ct.CDLL(str(build('bodygaps')))
def fullgap(q,e=None):
    if e is None:e=world()
    d=mj.MjData(e.model);q=np.ascontiguousarray(q,dtype='d')
    z=np.empty(len(q));ij=np.empty(len(q),'i')
    lib.all_dist(ct.c_void_p(e.model._address),ct.c_void_p(d._address),ptr(q),len(q),q.shape[1],ptr(z),ptr(ij))
    return z,ij
if __name__=='__main__':
    for f in sys.argv[1:]:
        with np.load(f) as data:q=data['raw'][:,80:131]
        t=time.time();z,ij=fullgap(q)
        print(f,time.time()-t,z[500:].min(),np.unique(ij[500:][z[500:]<0],return_counts=True))
