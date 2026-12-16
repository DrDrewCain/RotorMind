import {existsSync,mkdirSync,readdirSync,readFileSync,renameSync,writeFileSync} from "node:fs";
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

const resultOf=(decision,choice,seed)=>decision.trials.find(t=>String(t.choice)===String(choice)&&t.seed===seed)?.result??null;
const choicesOf=decision=>[...new Set(decision.trials.map(t=>String(t.choice)))];
const mean=values=>values.reduce((t,v)=>t+v,0)/values.length;

export function luckFreeChoice(decision,pick){
  const scored=choicesOf(decision).map(choice=>{
    const results=pick.map(seed=>resultOf(decision,choice,seed));
    return {choice,value:results.every(Boolean)?mean(results.map(r=>r.seconds)):Infinity};
  });
  const best=Math.min(...scored.map(s=>s.value));
  const tied=scored.filter(s=>s.value===best).map(s=>s.choice);
  return tied.includes(String(decision.taken))?String(decision.taken):tied[0];
}

const MEASURES=["seconds","energy","late"];

function scoredOrder(decision,pick,score){
  const choice=luckFreeChoice(decision,pick);
  const base=score.map(seed=>resultOf(decision,decision.taken,seed)),chosen=score.map(seed=>resultOf(decision,choice,seed));
  if(!base.every(Boolean))return {id:decision.id,skipped:"planner's choice undelivered"};
  if(!chosen.every(Boolean))return {id:decision.id,skipped:"picked choice undelivered"};
  const options=choicesOf(decision);
  const best=key=>mean(score.map((seed,k)=>Math.min(base[k][key],...options.map(c=>resultOf(decision,c,seed)).filter(Boolean).map(r=>r[key]))));
  const of=rows=>Object.fromEntries(MEASURES.map(key=>[key,mean(rows.map(r=>r[key]))]));
  return {id:decision.id,choice,taken:String(decision.taken),base:of(base),chosen:of(chosen),hindsight:Object.fromEntries(MEASURES.map(key=>[key,best(key)]))};
}

export function shares(orders,field="chosen"){
  return Object.fromEntries(MEASURES.map(key=>{
    const total=sum(orders.map(o=>o.base),key);
    return [key,total>0?(total-sum(orders.map(o=>o[field]),key))/total:0];
  }));
}

function drawer(seed){
  let s=(seed>>>0)||1;
  return ()=>{s^=s<<13;s>>>=0;s^=s>>>17;s^=s<<5;s>>>=0;return s/4294967296;};
}

export function bootstrapShare(orders,key,{field="chosen",draws=2000,seed=1}={}){
  const random=drawer(seed),share=rows=>{const total=sum(rows.map(o=>o.base),key);return total>0?(total-sum(rows.map(o=>o[field]),key))/total:0;};
  const values=Array.from({length:draws},()=>share(orders.map(()=>orders[Math.floor(random()*orders.length)]))).sort((a,b)=>a-b);
  return [values[Math.floor(.025*(draws-1))],values[Math.ceil(.975*(draws-1))]];
}

export function luckFreeGaps(decisions,{pick,score}){
  const rows=decisions.map(d=>scoredOrder(d,pick,score)),orders=rows.filter(r=>!r.skipped);
  return {orders:orders.length,picked:orders.filter(o=>o.choice!==o.taken).length,skipped:rows.filter(r=>r.skipped).map(r=>({id:r.id,why:r.skipped})),
    ...shares(orders),hindsight:shares(orders,"hindsight"),perOrder:orders};
}

export function pooledLuck(states,{draws=2000,seed=1}={}){
  const {perOrder,...gaps}=luckFreeGaps(states.flatMap(s=>s.decisions),states[0].seeds);
  const interval=field=>Object.fromEntries(MEASURES.map(key=>[key,bootstrapShare(perOrder,key,{field,draws,seed})]));
  return {episodes:states.length,...gaps,intervals:{...interval("chosen"),hindsight:interval("hindsight")}};
}

function context(city,seed,rovers,docks="start"){
  const index=readJson("assets/cities/index.json"),entry=index.cities.find(c=>c.slug===city||city.startsWith(c.slug));
  return {layer:readCity(city),manifest:readJson("assets/models/manifest.json"),source:readJson("assets/models/delivery_rover.json").source,
    place:entry?{lat:entry.center[0],lon:entry.center[1]}:{lat:45,lon:0},seed,rovers,docks};
}

export function replay(ctx,{seconds,drain,picks={},routes={},stopAfter=null,reseedAt=null}){
  const routePick=Object.keys(routes).length?(id,question)=>routes[id]??null:null;
  const world=roverWorld({layer:ctx.layer,manifest:ctx.manifest,seed:ctx.seed,rovers:ctx.rovers,source:ctx.source,routePick,docks:ctx.docks??"start"});
  return recordRovers(world,{seed:ctx.seed,seconds,place:ctx.place,drain,pick:order=>picks[order.id]??null,stopAfter,reseedAt});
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

export function seedNames(pick,score){
  return {pick:Array.from({length:pick},(_,k)=>"p"+(k+1)),score:Array.from({length:score},(_,k)=>"s"+(k+1))};
}

export function luckFree(ctx,{seconds,drain,path,budget,decision="machine",pick=5,score=5,began=performance.now()}){
  const kind=DECISIONS[decision],seeds=seedNames(pick,score),all=[...seeds.pick,...seeds.score];
  const state=existsSync(path)?JSON.parse(readFileSync(path)):{seeds,decisions:[]};
  if(!state.queue){
    const base=replay(ctx,{seconds,drain});
    state.base=episodeTotals(base);
    state.queue=base.decisions.filter(d=>measured(d)&&kind.choices(d).length>1).map(d=>({id:d.id,taken:kind.taken(d),choices:kind.choices(d),trials:[]}));
    save(path,state);
  }
  while(state.queue.length){
    const next=state.queue[0];
    for(const choice of next.choices)for(const seed of all){
      if(next.trials.some(t=>String(t.choice)===String(choice)&&t.seed===seed))continue;
      if((performance.now()-began)/1000>budget){save(path,state);return false;}
      const run=replay(ctx,{seconds,drain,...kind.force(next.id,choice),stopAfter:next.id,reseedAt:{id:next.id,seed:"luck:"+seed}});
      next.trials.push({choice,seed,result:measured(run.decisions.find(d=>d.id===next.id))});
    }
    state.decisions.push(next);
    state.queue.shift();
    save(path,state);
  }
  state.gaps=luckFreeGaps(state.decisions,state.seeds);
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

function reportLuck(out,decision,docks){
  const ending="-luckfree-"+decision+"-"+docks+".json";
  const states=readdirSync(out).filter(f=>f.endsWith(ending)).sort().map(f=>({name:f.slice(0,-ending.length),...JSON.parse(readFileSync(join(out,f)))})).filter(s=>s.gaps);
  const episodes=states.map(s=>({episode:s.name,orders:s.gaps.orders,picked:s.gaps.picked,seconds:s.gaps.seconds,hindsight:s.gaps.hindsight.seconds}));
  return {decision,docks,...(states.length?pooledLuck(states):{episodes:0}),byEpisode:episodes};
}

if(process.argv[1]===fileURLToPath(import.meta.url)&&process.argv.includes("luckreport")){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  console.log(JSON.stringify(reportLuck(flags.out??"data/q0-luck",flags.decision??"machine",flags.docks??"start")));
}else if(process.argv[1]===fileURLToPath(import.meta.url)){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  const out=flags.out??"data/q0-machine",city=flags.city??"boston",seed=Number(flags.seed??1),rovers=Number(flags.rovers??4);
  const seconds=Number(flags.seconds??1800),drain=Number(flags.drain??1800),budget=Number(flags.budget??180);
  mkdirSync(out,{recursive:true});
  const docks=flags.docks??"start",ctx=context(city,seed,rovers,docks),mode=flags.mode??"each",decision=flags.decision??"machine";
  const path=join(out,city+"-"+seed+"-"+mode+(mode==="luckfree"?"-"+decision+"-"+docks:"")+".json");
  const runners={greedy:()=>greedy(ctx,{seconds,drain,path,budget}),
    luckfree:()=>luckFree(ctx,{seconds,drain,path,budget,decision,pick:Number(flags.pick??5),score:Number(flags.score??5)}),
    each:()=>perDecision(ctx,{seconds,drain,path,budget,decision})};
  const done=(runners[mode]??runners.each)();
  const state=JSON.parse(readFileSync(path));
  const report={greedy:()=>({decided:state.decided.length,totals:state.totals??null}),
    luckfree:()=>({docks,decision,orders:state.decisions.length,left:state.queue.length,base:state.base,gaps:state.gaps?{...state.gaps,perOrder:undefined}:null}),
    each:()=>({orders:state.orders.length,left:state.queue.length,base:state.base,gaps:state.gaps??null})};
  console.log(JSON.stringify({city,seed,mode,done,...(report[mode]??report.each)()}));
}
