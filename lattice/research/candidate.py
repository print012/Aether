from assembly import *
def v2(level=.62,curves=(),fric=(0,1),sm=True):
 w=rootpush(level)
 if fric:w[13500]=1.
 for k in fric:install(w,13516+64*k,'newgrip'+str(k),field='weights')
 for name in curves:
  info=read('fit/'+name+'.json');install(w,2048+1024*info['bank'],name)
 if sm:w=soft(w,'Main',164)
 return w
def test_filter(g):
 A=Lab(10);w=v2()
 for a in ('Main','Walk','Legacy'):
  def sim(j):
   if a=='Main':
    q=A.point(j);y=A.run(q,3390,w)
   elif a=='Walk':
    q=get(A,j,'down');y=A.run(q,2550,w)
   else:
    q=A.point(j);y=A.run(q,2210,w)
   idx=slip(y).argmax()
   return [float(slip(y)[idx]),idx+q.pos,float(y[idx,3]),float(y[idx,4]),float(y[idx,1])]
  rows=A.map(sim,jobs4(g,[a]))
  print(a,len(rows),sum(q[0]>=.25 for q in rows),clean(sorted(rows,reverse=True)[:5]),A.stats(),flush=True)
def start():
 save_net('Birch',v2())
 devtest(['Birch'],['Main','Walk','Tempo','Legacy','Surge','Dash'],V,9)
if __name__=='__main__':
 if 'check'in sys.argv:test_filter([V,V2])
 else:start()
