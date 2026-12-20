import json,time
import experiment as e
out=[]
for total in (5,15,20):
    e.TOTAL=total
    e.TARGET=total//5
    e.transitions.cache_clear()
    start=time.time()
    q,rewards,states=e.train(episodes=1000000,seed=42)
    m=e.evaluate(states,q)
    m.update({'total':total,'target':e.TARGET,'episodes':len(rewards),'first':sum(rewards[:10000])/10000,'last':sum(rewards[-10000:])/10000,'seconds':round(time.time()-start,1)})
    out.append(m)
    print(json.dumps(m,ensure_ascii=False),flush=True)
open('results/additional_runs.json','w').write(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
