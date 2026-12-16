import {existsSync,mkdirSync,readFileSync,renameSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {roverWorld,recordRovers} from "./trip_record.js";
import {readCity} from "./city_file.js";

const root=new URL("../",import.meta.url);
const readJson=path=>JSON.parse(readFileSync(new URL(path,root)));

export function pricedRovers(decision){
  return decision.candidates.filter(c=>c.value!==null).map(c=>c.vehicle);
}

export function measured(decision){
  const o=decision?.outcome;
  if(!o?.delivered)return null;
  const finished=decision.at+o.seconds;
  return {vehicle:decision.machine.id,seconds:o.seconds,energy:o.energy,finished,late:Math.max(0,finished-decision.order.due)};
}

const sum=(rows,key)=>rows.reduce((t,r)=>t+r[key],0);

export function gaps(orders){
  const scored=orders.filter(o=>o.base);
  const best=key=>scored.map(o=>Math.min(o.base[key],...o.options.filter(Boolean).map(x=>x[key])));
  const share=(key,floor)=>{const total=sum(scored.map(o=>o.base),key);return total>0?(total-floor.reduce((t,v)=>t+v,0))/total:0;};
  return {orders:scored.length,withChoice:scored.filter(o=>o.options.length>1).length,
    seconds:share("seconds",best("seconds")),energy:share("energy",best("energy")),late:share("late",best("late")),
    lateSeconds:sum(scored.map(o=>o.base),"late")};
}

export function episodeTotals(episode){
  const done=episode.decisions.map(measured).filter(Boolean);
  return {delivered:done.length,seconds:sum(done,"seconds"),energy:sum(done,"energy"),late:sum(done,"late"),
    orders:episode.decisions.length+Object.keys(episode.excluded).length};
}

function context(city,seed,rovers){
  const index=readJson("assets/cities/index.json"),entry=index.cities.find(c=>c.slug===city||city.startsWith(c.slug));
  return {layer:readCity(city),manifest:readJson("assets/models/manifest.json"),source:readJson("assets/models/delivery_rover.json").source,
    place:entry?{lat:entry.center[0],lon:entry.center[1]}:{lat:45,lon:0},seed,rovers};
}

export function replay(ctx,{seconds,drain,picks={},routes={},stopAfter=null}){
  const routePick=Object.keys(routes).length?(id,question)=>routes[id]??null:null;
  const world=roverWorld({layer:ctx.layer,manifest:ctx.manifest,seed:ctx.seed,rovers:ctx.rovers,source:ctx.source,routePick});
  return recordRovers(world,{seed:ctx.seed,seconds,place:ctx.place,drain,pick:order=>picks[order.id]??null,stopAfter});
}

function save(path,value){
  writeFileSync(path+".tmp",JSON.stringify(value));
  renameSync(path+".tmp",path);
}

export const DECISIONS=Object.freeze({
  machine:{choices:d=>pricedRovers(d),taken:d=>d.machine.id,force:(id,choice)=>({picks:{[id]:choice}})},
  route:{choices:d=>Array.from({length:(d.route?.alternatives.length??0)+1},(_,k)=>k),taken:d=>d.route?.chosen??0,force:(id,choice)=>({routes:{[id]:choice}})}
});

export function perDecision(ctx,{seconds,drain,path,budget,decision="machine",began=performance.now()}){
  const kind=DECISIONS[decision];
  const state=existsSync(path)?JSON.parse(readFileSync(path)):{orders:[]};
  if(!state.base){
    const base=replay(ctx,{seconds,drain});
    state.base=episodeTotals(base);
    state.queue=base.decisions.filter(d=>measured(d)).map(d=>({id:d.id,base:measured(d),taken:kind.taken(d),choices:kind.choices(d)}));
    save(path,state);
  }
  while(state.queue.length){
    if((performance.now()-began)/1000>budget)return false;
    const next=state.queue[0];
    const options=next.choices.map(choice=>choice===next.taken?next.base:measured(replay(ctx,{seconds,drain,...kind.force(next.id,choice),stopAfter:next.id}).decisions.find(d=>d.id===next.id)));
    state.orders.push({id:next.id,base:next.base,options});
    state.queue.shift();
    save(path,state);
  }
  state.gaps=gaps(state.orders);
  save(path,state);
  return true;
}

export function greedy(ctx,{seconds,drain,path,budget,began=performance.now()}){
  const state=existsSync(path)?JSON.parse(readFileSync(path)):{picks:{},decided:[]};
  for(;;){
    if((performance.now()-began)/1000>budget)return false;
    const now=replay(ctx,{seconds,drain,picks:state.picks});
    const next=now.decisions.find(d=>!(d.id in state.picks)&&measured(d)&&pricedRovers(d).length>1);
    if(!next){
      state.totals=episodeTotals(now);
      save(path,state);
      return true;
    }
    const tried=pricedRovers(next).map(id=>({id,result:id===next.machine.id?measured(next):measured(replay(ctx,{seconds,drain,picks:{...state.picks,[next.id]:id},stopAfter:next.id}).decisions.find(d=>d.id===next.id))}));
    const best=tried.filter(t=>t.result).sort((a,b)=>a.result.finished-b.result.finished||a.result.energy-b.result.energy)[0];
    state.picks[next.id]=best?best.id:next.machine.id;
    state.decided.push({id:next.id,planner:next.machine.id,chosen:state.picks[next.id],tried});
    save(path,state);
  }
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  const out=flags.out??"data/q0-machine",city=flags.city??"boston",seed=Number(flags.seed??1),rovers=Number(flags.rovers??4);
  const seconds=Number(flags.seconds??1800),drain=Number(flags.drain??1800),budget=Number(flags.budget??180);
  mkdirSync(out,{recursive:true});
  const ctx=context(city,seed,rovers),mode=flags.mode??"each",decision=flags.decision??"machine";
  const path=join(out,city+"-"+seed+"-"+mode+".json");
  const done=mode==="greedy"?greedy(ctx,{seconds,drain,path,budget}):perDecision(ctx,{seconds,drain,path,budget,decision});
  const state=JSON.parse(readFileSync(path));
  console.log(JSON.stringify({city,seed,mode,done,...(mode==="greedy"?{decided:state.decided.length,totals:state.totals??null}:{orders:state.orders.length,left:state.queue.length,base:state.base,gaps:state.gaps??null})}));
}
