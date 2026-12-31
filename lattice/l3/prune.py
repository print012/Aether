from surrogate import *
def prune(aux):
 v=aux.copy();v[179592:475248]=0.;v[483377:515337+2*15524+320+12]=0.
 return v
if __name__=='__main__':
 old,p=harbor();q=prune(old)
 print('nnz',np.count_nonzero(body(q)))
 policy=Policy(params=(old,p));variant=Policy(params=(q,p))
 def test(t):
  arm,i,l=t;inputs=case(arm,F,i,l)
  r=policy.emit(*inputs);s=variant.emit(*inputs)
  n=min(len(r['raw']),len(s['raw']));delta=np.max(abs(r['raw'][:n,181:225]-s['raw'][:n,181:225]),1)
  j=np.argmax(delta>0)
  return [arm,i,l,delta.max(),int(j),s['l2'][j//4,12:14].tolist()]
 tests=[(arm,i,l)for arm in ['Main','Dash','Surge','Walk','Double','Hard','Lane','Tempo']for i in (0,5,10,15)for l in (1,-1)]
 with cf.ThreadPoolExecutor(14)as pool:
  z=list(pool.map(test,tests))
 dump('results/prune.json',z)
 print(len(z),sum(not t[3]for t in z),[t for t in z if t[3]][:12],flush=True)
