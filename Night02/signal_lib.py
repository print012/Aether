from chain import *
siglib=ct.CDLL(str(build('signals')))
def sig(y,count):
    r=np.zeros((count,48))
    siglib.signals(*map(addr,[y,len(y),count,r]))
    return r
def brief(z):
    z=z.reshape(-1,48)
    return np.round([z[:,0].max(),z[:,1].min(),z[:,2].min(),z[:,3].max(),z[:,4].max(),z[:,5].min(),z[:,6].mean(),z[:,7].mean(),z[:,8].mean(),z[:,9].sum(),z[:,11].max(),abs(z[:,12]).max()],3).tolist()
def fail2(z):
    return (z[...,0]>=.25)|(z[...,1]<30)|(z[...,2]<30)|(z[...,5]<0)|(z[...,9]>0)|(z[...,11]>60)
def scan(A,B,n,cnt):
    vals=np.stack(list(A.pool.map(lambda r:sig(A.run(r,n=n),cnt),B)))
    print('id failed peakSlip H lift BW pen gap speed air rom glitch place dev')
    for j,z in enumerate(vals.transpose(1,0,2)):print(j,int(z[0,10]),int(fail2(z).sum()),*brief(z))
    return vals
if __name__=='__main__':
    A=Arena(sys.argv[1],os.getenv('ACTOR','actorSpring'),int(os.getenv('JOBS',6)))
    combine(A,sys.argv[2:])
    B=A.bank(int(os.getenv('COUNT',24)),stopid=int(os.getenv('STOP',1)),base=int(os.getenv('OFFSET',0)))
    scan(A,B,int(os.getenv('LEN',1140)),int(os.getenv('CNT',17)))

