from learn import *
from collections import Counter
def combine(A,files):
    for f in files:
        spec=f.split(':')
        if len(spec)==1:ids=slice(None)
        else:ids=list(map(int,spec[1].split(',')))
        with np.load(spec[0]) as obj:view(A.w)[ids]=view(obj['w'])[ids]
def summarize(ys,stop=None):
    items={};patterns=Counter()
    for n,y in enumerate(ys):
        bs=blocks(y)
        met=metric(y,len(bs))
        pattern=[]
        for j,(a,b) in enumerate(bs):
            k=int(y[a,0]);key=str(k)
            if k==43:key='first' if not pattern or pattern[-1]!=43 else 'steady'
            if k==49:key='restore1' if not pattern or pattern[-1]!=49 else 'restore+'
            if k<0 or b-a<45:continue
            pattern.append(k)
            items.setdefault(key,[]).append((n,met[j]))
        patterns[tuple(i for i in pattern if i not in (43,49,51,53,55))]+=1
    print('count',len(ys),'patterns',len(patterns),patterns.most_common(1))
    print('id      count fail slip(median/95/max)    min H/lift   peakBW pMM gapM   v     Air  ROM  status')
    for k,w in items.items():
        z=np.stack([e for n,e in w])
        fail=(z[:,1]>=.25)|(z[:,2]<30)|(z[:,3]<30)|(z[:,6]<0)|(z[:,10]>0)
        print('%8s %4d %4d %.3f %.3f %.3f  %4.1f %4.1f  %4.2f %4.1f %4.1f %5.3f %4.1f %4.1f %3d'%(k,len(z),fail.sum(),*np.percentile(z[:,1],[50,95,100]),z[:,2].min(),z[:,3].min(),z[:,4].max(),z[:,5].max(),z[:,6].min(),z[:,7].mean(),z[:,8].mean(),z[:,9].mean(),(z[:,10]>0).sum()))
def screen(A,count=32,group='Practice',base=0,stopid=1,n=4300,**kw):
    B=A.bank(count,group,stopid,base,**kw)
    ys=list(A.pool.map(lambda r:A.run(r,n=n),B))
    summarize(ys);print('steps',A.steps,A.cost)
    return B,ys
if __name__=='__main__':
    A=Arena(sys.argv[1],os.getenv('ACTOR','actorFlex'),int(os.getenv('JOBS','10')))
    combine(A,sys.argv[2:])
    screen(A,count=int(os.getenv('COUNT','36')),group=os.getenv('GROUP','Practice'),base=int(os.getenv('OFFSET','0')),**json.loads(os.getenv('KW','{}')))

