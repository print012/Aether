from common import *
from build import build
import ctypes as c
libdist=c.CDLL(str(build('distance')))
def gaps(q,e=None):
    if e is None:e=world()
    tmp=mj.MjData(e.model)
    q=np.ascontiguousarray(q,dtype='d').reshape((-1,51))
    z=np.zeros((len(q),10))
    libdist.distances(c.c_void_p(e.model._address),c.c_void_p(tmp._address),c.c_void_p(q.ctypes.data),len(q),51,c.c_void_p(z.ctypes.data))
    return z
def geometry(r,e=None):
    z=gaps(np.vstack([r['q0'],r['raw'][:,80:131]]),e)
    on=4*np.flatnonzero(r['command'][:,0]>.02)[0]
    def summary(a):
        if not len(a):return {}
        return {k:dict(minMm=s.min()*1000,overlapMs=(s.min(1)<0).sum()*5) for k,s in [('hand',a[:,:2]),('forearm',a[:,2:4]),('upperArm',a[:,4:6]),('toe',a[:,6:7]),('heel',a[:,7:8]),('leg',a[:,8:9]),('shoulderAttachment',a[:,9:10])]}
    return dict(initialMm=z[0]*1000,prefix=summary(z[1:on+1]),during=summary(z[on+1:]),afterFirst=summary(z[on+240:]))
if __name__=='__main__':
    e=world()
    for path in sys.argv[1:]:
        with np.load(path) as f:
            t=time.perf_counter();g=geometry(f,e)
            print(path,'%.3fs'%(time.perf_counter()-t),'initial toe mm',round(g['initialMm'][6],2))
            for k in ['during','afterFirst']:
                print(k,' '.join('%s %.1f/%d'%(n,d['minMm'],d['overlapMs']) for n,d in g[k].items()))
