"""Pre-paired analysis. Clusters are initial poses within an evaluation family. No individual steps or repeated routes are treated as independent trials."""
from match4 import *
from match5 import *
def average(v,k):
 z=[q[k]for q in v if q.get(k)is not None]
 return float(np.mean(z)) if z else None
def med(v,k):
 z=[q[k]for q in v if q.get(k)is not None]
 return float(np.median(z))if z else None
def val(v,k):
 return sum(int(q[k])for q in v)
def issues(v):
 return Counter(key for r in v if not r['passed']for key in r['why'].split('|')if key)
def joined(a,b,keys):
 ma={tuple(p[k]for k in keys):p for p in a}
 mb={tuple(p[k]for k in keys):p for p in b}
 assert len(a)==len(b)==len(ma)==len(mb) and set(ma)==set(mb)
 return [(ma[k],mb[k])for k in sorted(ma)]
@lru_cache(None)
def reindex4(n):
 return np.random.default_rng(12044301+n).integers(0,n,(50000,n),dtype='i')
def pairtest(cases,column,clusters,skip=()):
 def group(x):return tuple(x[k]for k in clusters)
 units=defaultdict(list);gained=lost=0;delta=[]
 for a,b in cases:
  assert group(a)==group(b)
  v=float(a[column])-float(b[column]);delta.append(v);units[group(a)].append(v)
  gained+=int(v>0);lost+=int(v<0)
 n=len(units)
 if not n:return {}
 assert len(set(len(v)for v in units.values()))==1
 scores=np.array([np.mean(vals)for k,vals in sorted(units.items())])
 spread=scores[reindex4(n)].mean(1)
 low,high=np.percentile(spread,[2.5,97.5])
 return dict(n=len(cases),different=len(cases)-delta.count(0.),net=sum(delta),gain=gained,lost=lost,same=len(cases)-gained-lost,nBodies=n,more=int(sum(scores>0)),less=int(sum(scores<0)),equal=int(sum(scores==0)),delta=np.mean(delta),lo=low,hi=high)
def joint_mean(pairs,k):
 q=[(x[k],y[k])for x,y in pairs if x.get(k)is not None and y.get(k)is not None]
 if not q:return [0,None,None,None]
 return [len(q),float(np.mean([t[0]for t in q])),float(np.mean([t[1]for t in q])),float(np.mean([t[0]-t[1]for t in q]))]
def group4(items):
 data=dict(n=len(items),passed=val(items,'passed'),complete=val(items,'completed'),park=val(items,'stopped'),withZero=val(items,'strictZero'),mixed=val(items,'mixed'),zero=val(items,'fromReset'),old=val(items,'legacy'),slipFailures=sum(u['slip']>=.25 for u in items),negativeGap=sum(u['gapMM']is not None and u['gapMM']<0 for u in items),allReach=sum(u['race']is not None for u in items),above2=sum((u['race']or 0)>=2 and u['passed']for u in items),peakMean=average(items,'slip'),worst=max(x['slip']for x in items),overRoll=sum((x['rollMM']or 0)>=50 for x in items),steps=val(items,'steps'),changed=val(items,'changedSteps'),failures=issues(items))
 for k in ['rollMM','stopDelay','impact','cruise','race','knee','hip','armFoot','comMM','penMM','angle','lateralMM','loadRate','meanInfUs','p95','rmsVelocity','tempoRMSE','lifting','raceSlip','airMs','alternating']:
  data[k]=average(items,k)
 data['worstPassed']=max((q['slip']for q in items if q['passed']),default=None)
 data['leastClear']=min((q['clearanceMM']for q in items if q['passed']),default=None)
 data['leastLift']=min((q['liftMM']for q in items if q['passed']),default=None)
 data['maxSlew']=max(x['slew']for x in items)
 return data
def table4(r,areas):
 rows=[];pairs=[];compare=[]
 for area,test,selector in areas:
  vv=[u for u in r if selector(u)]
  a={m:[x for x in vv if x['model']==m]for m in PRIMARY}
  both=joined(a['L34'],a['L3'],['group','arm','index','side'])
  for n,v in a.items():
   row=dict(scope=area,task=test,model=n,**group4(v))
   row['bothSides']=sum(a and b for a,b in zip(*[[x['passed']for x in sorted(v,key=lambda q:(q['group'],q['arm'],q['index'],q['side']))][k::2]for k in [0,1]]))
   rows.append(row)
  grouped=['index']if area=='legacy'else ['group','index']
  for column in ['passed','completed','strictZero','mixed']:
   if area=='legacy':
    totals=dict(gain=sum(u[column]and not v[column]for u,v in both),lost=sum(v[column]and not u[column]for u,v in both))
    gain=totals['gain'];lost=totals['lost']
    data=dict(n=len(both),different=gain+lost,net=gain-lost,gain=gain,lost=lost,same=len(both)-gain-lost,nBodies=32,more=None,less=None,equal=None,delta=(gain-lost)/len(both),lo=None,hi=None)
   else:data=pairtest(both,column,grouped)
   pairs.append(dict(scope=area,task=test,endpoint=column,**data))
  q=dict(scope=area,task=test)
  for k in ['race','impact','knee','penMM','armFoot','comMM','hip','loadRate','raceSlip','airMs','angle','lateralMM','rmsVelocity','tempoRMSE','slip','rollMM']:
   n,w,v,d=joint_mean(both,k)
   q.update({k+'N':n,k+'L34':w,k+'L3':v,k+'Delta':d})
  compare.append(q)
 return rows,pairs,compare
def scopes():
 yield 'fresh','all',lambda x:x['group'] in (B,B2)
 for arm in NEWARMS:
  yield 'fresh',arm,lambda x,a=arm:x['group']in (B,B2)and x['arm']==a
 for group in (B,B2,OLD):
  yield group,'all',lambda x,g=group:x['group']==g
  for arm in NEWARMS:
   yield group,arm,lambda x,a=arm,g=group:x['group']==g and x['arm']==a
 yield 'clear','Clear',lambda x:x['group']=='Final'
 for label,arms in [('six',ARMS[:6]),('eight',ARMS)]:
  yield 'legacy',label,lambda x,a=arms:x['group'] in (OLD,'Final')and x['arm']in a
def brief_force(v):
 return dict(n=len(v),passed=val(v,'passed'),complete=val(v,'completed'),resume=val(v,'resumed'),stopped=val(v,'stopped'),slipFail=sum(x['slip']>=.25 for x in v),avgPeak=average(v,'slip'),medianPeak=med(v,'slip'),avgEarly=average(v,'earlySlip'),medianEarly=med(v,'earlySlip'),worst=max(x['slip']for x in v),neg=sum(x['gapMM']<0 for x in v),meanLate=average(v,'lateSlip'),meanFirstMs=average(v,'firstRecoveryMs'),meanNs=average(v,'Ns'),firstN=sum(x['firstRecoveryMs']is not None for x in v),causes=issues(v))
def savecsv(filename,rows):
 csvwrite(D/'results'/filename,[{k:json.dumps(v,ensure_ascii=False,separators=(',',':'))if isinstance(v,(list,dict))else v for k,v in r.items()}for r in rows])
def run4():
 verify4();q=archive4()
 assert len(q)==1888 and verifygroups(q)
 raw=[q[identifier(j)]['metrics']for j in roles() if j[0]=='motor']
 force=[q[identifier(j)]['metrics']for j in roles() if j[0]=='stress']
 assert len(raw)==1408 and len(force)==480
 rows,pairs,metrics=table4(raw,scopes())
 forceTab=[];forcePairs=[]
 for level,d in PRESSURE:
  x=[r for r in force if r['meanN']==level and r['direction']==d]
  for tag in PRIMARY+[CONTROL]:
   y=[r for r in x if r['model']==tag]
   forceTab.append(dict(direction=d,level=level,model=tag,**brief_force(y)))
  for tag in ['L3',CONTROL]:
   z=joined([v for v in x if v['model']=='L34'],[v for v in x if v['model']==tag],['group','index','side'])
   forcePairs.append(dict(direction=d,level=level,reference=tag,**pairtest(z,'passed',['index'])))
 for key,obj in [('motor_trials',raw),('motor_scores',rows),('paired4',pairs),('quality',metrics),('stress_trials',force),('stress_scores',forceTab),('stress_paired',forcePairs)]:savecsv(key+'.csv',obj)
 historical=[x for x in rows if x['scope']=='legacy'and x['model']=='L3']
 assert [v['passed']for v in historical]==[140,186]
 audit=dict(n=len(raw)+len(force),motorSteps=val(raw,'steps'),forceSteps=val(force,'steps'),maxLoad=max([x['dLoad']for x in raw]+[x['loadDelta']for x in force]),maxSlip=max([x['dSlip']for x in raw]+[x['slipDelta']for x in force]),max20=max(x['slew']for x in raw),matched=864,previousExact=256)
 dump('results/stat4.json',dict(motor=rows,paired=pairs,comparison=metrics,pressure=forceTab,controls=forcePairs,audit=audit))
 for a in rows:
  if a['scope'] in ('fresh','clear','legacy')or a['task']=='all':
   print(a['scope'],a['task'],a['model'],a['n'],a['passed'],a['complete'],a['withZero'],a['mixed'],a['slipFailures'],flush=True)
 for a in forceTab:print(a['direction'],a['level'],a['model'],a['passed'],a['complete'],a['resume'])
 print(audit)
def run5analysis():
 verify5();q=archive5()
 assert len(q)==672 and verify5groups(q)
 raw=[q[name5(j)]['metrics'] for j in tasks5()]
 tab=[];pairs=[];land=[]
 for j in tasks5():
  r=q[name5(j)]
  for g in r['landings']:
   land.append(dict(uid=r['metrics']['uid'],agent=j[-1],number=g['j']+1,side=g['side'],time=(g['t']+1)*.005,targetX=g['target'][0],targetZ=g['target'][1],actualX=g['actual'][0],actualZ=g['actual'][1],errorMM=g['errorMM'],force=g['minForce'],loaded=g['loaded'],hit=g['hit']))
 for k in [*NMARK,'all']:
  z=[r for r in raw if k=='all'or r['kind']==k]
  for method in METH:
   chosen=[r for r in z if r['agent']==method]
   g=[a for a in land if a['agent']==method and (k=='all'or a['uid'].startswith(k+'_'))]
   assert val(chosen,'hits')==val(g,'hit')
   qt=dict(task=k,agent=method,n=len(chosen),passed=val(chosen,'passed'),allHits=val(chosen,'allHits'),motion=val(chosen,'motion'),reached=val(chosen,'completed'),stopped=val(chosen,'stopped'),total=val(chosen,'targets'),observed=len(g),hits=val(chosen,'hits'),loaded=val(chosen,'loaded'),mean=average(g,'errorMM'),median=med(g,'errorMM'),p95=np.percentile([a['errorMM']for a in g],95)if g else None,worst=max((a['errorMM']for a in g),default=None),steps=val(chosen,'stepCount'),meanStepUs=sum(a['decisionUs']for a in chosen)/max(1,len(g)),failures=issues(chosen))
   tab.append(qt)
   print(k,method,qt['passed'],qt['allHits'],qt['motion'],qt['hits'],qt['total'],round(qt['mean']or 0,3))
   if method!='Split':
    both=joined([v for v in z if v['agent']=='Split'],chosen,['uid'])
    pairs.append(dict(task=k,reference=method,**pairtest(both,'passed',['index'])))
 for name,ls in [('recall_trials.csv',raw),('recall_scores.csv',tab),('recall_paired.csv',pairs),('landings.csv',land)]:savecsv(name,ls)
 metric=dict(n=len(raw),steps=val(raw,'stepCount'),bodies=16,matched=96,maxSlip=max(x['dSlip']for x in raw),maxLoad=max(x['dLoad']for x in raw))
 dump('results/stat5.json',dict(recall=tab,pairs=pairs,audit=metric))
 print(metric)
if __name__=='__main__':
 if 'motor'in sys.argv:run4()
 if 'recall'in sys.argv:run5analysis()
