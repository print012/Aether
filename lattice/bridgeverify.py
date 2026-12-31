"""Independent rerun and repair of a postprocessing unit error only. Frozen simulator, records, forces, marks and criteria remain read-only.
The initial prefixCommand field used a 5ms sample count on a 20ms sequence. It extended past the entry into the target area.
Compute a stricter and correctly aligned fingerprint through the last actual command BEFORE the first target for every rerun.
"""
from bridge5 import *
# Supply the two aggregation helpers missing from the original frozen module.
import bridge5, analysis4
bridge5.val=analysis4.val
bridge5.average=analysis4.average
def renew(item):
 j,ref=item
 q,r,s,z,m=run_link(j)
 fresh=json.loads(json.dumps(dict(job=j,row=q,landings=m['targets5']),default=lambda v:v.tolist(),allow_nan=False))
 assert fresh['landings']==ref['landings']and fresh['job']==ref['job']
 for k,v in fresh['row'].items():
  if k not in ('decisionUs','wall'):assert ref['row'][k]==v,(j,k)
 # Reference is expressed in controller ticks, each comprising four 5 ms integration steps.
 first=next(x['start']for x in s['events']if x['tag']=='mark')
 assert first*4>s['end'] and int(z['pre'][0,33])==4*first
 opening=begin5(BR,j[0],j[1],'Relay')[1]
 assert np.array_equal(opening,r['command'][:len(opening)])
 prefix=ahash(r['command'][:first])
 return j,dict(prefixCommand=prefix,opening=ahash(opening),prefixTicks=first,throughPulse=ahash(r['command'][:(s['end']+3)//4]),forceThroughTargets=ahash(r['pulse'][:4*first]))
def verify_link(workers,save=False):
 bridge_check();t=time.time();data=load_link()
 assert len(data)==384 and sha('bridge.lock.json')=='26ed8a441935b4d3a0abf9080db0c7e836a1d1a498751ceeb281747d87c75402'
 assert calibrate_all(workers)==read('docs/field_calibration.json')
 tasks=bridge_jobs()
 with cf.ProcessPoolExecutor(workers)as pool:
  for i,(j,c) in enumerate(pool.map(renew,[(x,data[tuple(x)])for x in tasks],buffersize=2*workers)):
   data[tuple(j)]['row'].update(c)
   if i%32==31:print('verified',i+1,len(tasks),round(time.time()-t,2),flush=True)
 for i in range(0,len(tasks),6):
  rows=[data[tuple(j)]['row']for j in tasks[i:i+6]]
  for col in ('opening','prefixTicks','prefixCommand','throughPulse','forceThroughTargets','goal','q0','impulseSHA','plan'):
   assert len(set(row[col]for row in rows))==1,(tasks[i],col,[r[col]for r in rows])
 rows,report=summarize_link(data)
 report.update(allInputsThroughFirstMark=True,records=sha('results/bridge.jsonl'),pin=sha('bridge.lock.json'),correction='prefixCommand used 5ms count in 20ms array. Corrected digest uses every intent through the last command before the first mark; raw records unchanged.',code=sha(__file__),workers=workers,rerun=time.time()-t,fullRecalibration=True,allRawDecisionsAndLandingsExact=True)
 if save:
  assert not (D/'results/bridge.json').exists()
  savecsv('bridge_trials.csv',rows);dump('results/bridge.json',report)
 else:
  old=read('results/bridge.json')
  assert report['code']==old['code'] and report['records']==old['records']
  assert json.loads(json.dumps(report['summary'],default=lambda z:z.tolist()))==old['summary']
 print('VERIFIED',report['n'],report['steps'],report['rerun'],flush=True)
if __name__=='__main__':verify_link(int(sys.argv[1]),'save'in sys.argv)
