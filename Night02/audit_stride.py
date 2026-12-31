"""Read-only evaluation tables for the prospective second release; recompute initial overlap and data pairing."""
from book import *
import stride
from bodygaps import fullgap
def make():
    plan=stride.sync();e=world();results=read('stride/results.json');checks={tuple(z['key']):z for z in results['checks']}
    assert len(checks)==len(stride.ALL)==256
    rows=[];matches=[];root=[];stats={};net={}
    for i in range(16):
        for leg in [1,-1]:
            key0=f'Stride{i:03d}_'+('L'if leg==1 else 'R');original=None;seen={};z0={}
            for arm in stride.ALGORITHMS:
                key=(arm,i,leg);d=stride.locate(key);b=checks[key]
                assert b['sha']==sha(d/'verified.json')
                with np.load(d/'real.npz')as f:x=f['raw'];q0=f['q0'];c=f['command']
                if original is None:original=q0
                assert np.array_equal(original,q0) and stride.ahash(q0)==plan['q0'][key0[:-2]]
                s=read(d/'spec.json');m=read(d/'score.json')
                u=stride.proof_grade(m,x,s,arm);stride.equal(b['joint'],u)
                n=int(np.flatnonzero(c[:,0]>.02)[0])*4;zz,pair=fullgap(np.vstack([q0,x[:n,80:131]]),e);p=int(zz.argmin())
                target=plan['assign'][arm];w=plan['models'][target][0]
                r=trialrow(d);assert r['weight']==sha(w)
                r.update(group='Stride',faults='|'.join(m['mixedFailures']+u['extra']),model=target,initMinMM=zz.min()*1000,initStaticMM=zz[0]*1000,
                       initPair=str(pair[p]//100)+'/'+str(pair[p]%100),initTimeMs=p*5,firstOverlapMs=int(np.flatnonzero(zz<0)[0])*5 if zz.min()<0 else None,
                       **{k:v for k,v in u.items()if k!='extra'})
                assert u['combined']==(r['faults']=='')
                rows.append(r)
                if arm in ('Main','Dash'):continue
                seen[arm]=(c,x)
                if arm.endswith('Straight'):
                    z0[arm]=r
                else:
                    q=arm.removesuffix('Hard').removesuffix('Lane')+'Straight'
                    a,y=seen[q]
                    nt=4*int(np.flatnonzero(c[:,1]!=a[:,1])[0])
                    assert np.array_equal(c[:,0],a[:,0])
                    assert nt<=min(len(x),len(y)) and np.array_equal(x[:nt],y[:nt])
                    matches.append(dict(id=key0,control=q,test=arm,prefixSteps=nt))
                if arm.startswith('Old'):
                    a,y=seen[arm[3:]]
                    assert np.array_equal(c,a)
                    first=np.max(abs(y[0,181:225]-x[0,181:225]))
                    assert first<=.1+1e-7
            a=z0['Straight'];b=z0['OldStraight']
            root.append(dict(id=key0,gapMM=a['initStaticMM'],oldMin=b['initMinMM'],newMin=a['initMinMM'],oldOverlapMs=b['firstOverlapMs'],newOverlapMs=a['firstOverlapMs'],oldPair=b['initPair'],newPair=a['initPair']))
    write_csv('evidence/stride.csv',rows);write_csv('evidence/stride_matched.csv',matches);write_csv('evidence/stride_start.csv',root)
    for arm in stride.ALGORITHMS:
        x=[r for r in rows if r['arm']==arm];n=len(x);assert n==32
        nums={k:sum(bool(r[k])for r in x)for k in ['combined','steady','passed200','passR2','fromReset','racePass','completed','stop','turn','safeEnd']}
        def summary(k):
            v=[float(r[k])for r in x if r[k]is not None]
            return [min(v),np.mean(v),max(v)]if v else None
        data={k:summary(k)for k in ['race','cruise','slip','gap0','gapMM','clearMm','liftMm','angle','lateralMM','initMinMM','initStaticMM','impact','raceSlip','penetration','knee','stopLag']}
        data['meanAbsEndMm']=np.mean([abs(r['endMM']) for r in x if r['endMM']is not None])
        cases=[r for r in x if r['combined']]
        data['passSpeed']=np.mean([r['velocity'] for r in cases]) if cases else None
        data['minFlightLandings']=min([r['alternating']for r in cases],default=None)
        data['worstPassingSlip']=max([r['slip']for r in cases],default=None)
        data['pairsBoth']=sum(x[i]['combined'] and x[i+1]['combined'] for i in range(0,n,2))
        data['earlyOverlaps']=sum(r['initMinMM']<0 for r in x)
        data['causes']=Counter(u for r in x for u in r['faults'].split('|') if u)
        stats[arm]=dict(n=n,**nums,**data)
        print(arm,nums['combined'],nums['steady'],nums['passed200'],data['earlyOverlaps'],data['causes'],flush=True)
        if arm.startswith('Old'):
            new=[r for r in rows if r['arm']==arm[3:]]
            assert [q['uid']for q in new]==[q['uid']for q in x]
            delta=np.array([int(b['combined'])-int(a['combined'])for a,b in zip(x,new)])
            w=np.random.default_rng(572985).integers(0,16,(20000,16))
            net[arm[3:]]=dict(change=delta.mean(),get=int((delta>0).sum()),lost=int((delta<0).sum()),same=int((delta==0).sum()),ci=np.percentile(delta.reshape(16,2).mean(1)[w].mean(1),[2.5,97.5]))
    dump('evidence/stride.json',dict(attempts=256,steps=results['steps'],examined=plan['examined'],arms=stats,methods=net,nComparable=len(matches),verifiedPrefix=sum(r['prefixSteps']for r in matches)))
if __name__=='__main__':make()
