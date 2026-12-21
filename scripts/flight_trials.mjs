// Isolate controller performance from learned one-second predictions.
// Stop orders after ten minutes, then allow ten more for every order to finish.
import {readFileSync,mkdirSync,writeFileSync} from "node:fs";
import {gzipSync} from "node:zlib";
import {fileURLToPath} from "node:url";
import {join} from "node:path";
import {readCity} from "./city_file.js";
import {droneWorld,recordDrones} from "./trip_record.js";
import {hoverOver} from "./delivery.js";
import {bid} from "./dispatch.js";
import {placeFor} from "./sky.js";
import {simulatorDigest} from "./collect_trips.js";

export function auditFleet({poses,space,energy}){
  const scale=space.site.city?.scale??1;
  const orders=new Map(),assigned=new Map(),choices=[];
  const result={ticks:0,unsafeTicks:0,separationTicks:0,emptyInFlightTicks:0,orders:0,completed:0,
    onTarget:0,withinDeadline:0,wrongPickup:0,wrongDelivery:0,largestMissMetres:0};
  const miss=(p,q)=>Math.hypot(p.x-q.x,p.y-q.y,p.z-q.z)/scale;
  return {
    result,choices,
    order(o,fleet){
      if(orders.has(o.id))throw Error("Duplicate order");
      orders.set(o.id,{start:hoverOver(space,o.from.set),end:hoverOver(space,o.to.set),due:o.due});
      result.orders++;
      // Freeze all feasible options before the dispatcher picks a vehicle.
      const {start:from,end:to}=orders.get(o.id);
      const options=fleet.vehicles.filter(v=>!v.busy).map(vehicle=>bid(vehicle,{...o,from,to,kind:"deliver",at:fleet.clock}))
        .filter(b=>Number.isFinite(b.value)).map(b=>({id:b.vehicle,distance:b.nearness/scale,...b.features}));
      choices.push({id:o.id,at:fleet.clock,options});
    },
    event(e,time){
      if(e.event==="dispatch"&&orders.has(e.id))assigned.set(e.drone,orders.get(e.id));
      if(!["pickup","delivered"].includes(e.event))return;
      const task=assigned.get(e.drone);
      if(!task||task.done)throw Error("Unmatched delivery");
      const pickup=e.event==="pickup";
      const error=miss(poses[e.drone-1],pickup?task.start:task.end);
      result.largestMissMetres=Math.max(result.largestMissMetres,error);
      if(pickup){
        task.collected=error<=.01;
        if(!task.collected)result.wrongPickup++;
        return;
      }
      task.done=true;
      result.completed++;
      if(time<=task.due)result.withinDeadline++;
      if(error<=.01&&task.collected)result.onTarget++;
      else result.wrongDelivery++;
    },
    tick(fleet){
      result.ticks++;
      let unsafe=false,close=false,flat=false;
      for(const [i,p] of poses.entries()){
        if(!space.safe(p.x,p.y,p.z))unsafe=true;
        if(energy.charge(i)<=0){
          const v=fleet.velocities[i];
          if(Math.hypot(v.x,v.y,v.z)>1e-6)flat=true;
        }
        for(let j=0;j<i;j++){
          const q=poses[j];
          if(Math.abs(q.y-p.y)<1&&Math.hypot(q.x-p.x,q.z-p.z)<1.2)close=true;
        }
      }
      if(unsafe)result.unsafeTicks++;
      if(close)result.separationTicks++;
      if(flat)result.emptyInFlightTicks++;
    }
  };
}

// Record short-term acceleration and winch progress, never future plan frames.
export function instruments(world){
  const keys=world.poses.map((_,i)=>"D"+(i+1));
  const rows=Object.fromEntries(keys.map(id=>[id,[]]));
  let next=0,previous;
  function tick(fleet,time){
    if(time+1e-9<next){
      if(!previous&&time+1e-9>=next-.15)previous=fleet.velocities;
      return;
    }
    const jobs=new Map(fleet.errands.map(job=>[job.index,job]));
    const old=previous??fleet.velocities,targets=fleet.targets,intent=fleet.flightIntent;
    keys.forEach((key,i)=>{
      const job=jobs.get(i),w=job?.winch,v=old[i];
      rows[key].push([v.x,v.y,v.z,w?(w.stage==="pickup"?1:-1)*w.t/(w.down+w.up):0,
        Number(Boolean(targets[i])),Number(Boolean(job)),Number(Boolean(job?.carrying)),fleet.watchSeconds,Number(fleet.scanning),...intent[i]]);
    });
    previous=null;
    next++;
  }
  return {tick,rows};
}

const cities=["amsterdam","beijing","berlin","boston","chicago-downtown","dubai","london","miami","paris","shanghai","singapore","sydney","tokyo","toronto"];
const testSites=["new-york","san-francisco","hong-kong","valley","coast","spider"];
const trials={
  train:{seeds:[200,201,202],sites:[...cities,"camp","canyon","coast","fields","spider"]},
  validation:{seeds:[231,232],sites:["munich","seattle","vancouver","camp","canyon"]},
  holdout:{seeds:[521,522,523],sites:testSites},
  weather:{seeds:[621,622,623],sites:testSites}
};

if(process.argv[1]===fileURLToPath(import.meta.url)){
  const out=process.argv[2],split=process.argv[3]??"holdout",plan=trials[split];
  if(!Object.hasOwn(trials,split))throw Error("Unknown split");
  const offset=Number(process.argv[4]??0);
  if(!Number.isSafeInteger(offset)||offset<0||offset>100000)throw Error("Invalid seed offset");
  if(!out)throw Error("Specify a fresh output directory");
  mkdirSync(out,{recursive:true});
  const load=name=>JSON.parse(readFileSync(new URL("../assets/"+name,import.meta.url)));
  const manifest=load("models/manifest.json"),index=load("cities/index.json"),simulator=simulatorDigest();
  for(const base of plan.seeds)for(const name of plan.sites){
    const seed=base+offset;
    const city=index.cities.find(c=>c.slug===name);
    const place=city?{lat:city.center[0],lon:city.center[1]}:placeFor({kind:name},[],0);
    const world=droneWorld({kind:city?"city":name,seed,manifest,layer:city?readCity(name):null});
    const audit=auditFleet(world),sample=instruments(world),exam=split==="holdout"||split==="weather";
    const weather=split==="weather"||(!exam&&seed%2===1);
    const script=(fleet,time)=>{sample.tick(fleet,time);if(exam)audit.tick(fleet);};
    const episode=recordDrones(world,{seed,seconds:exam?1200:900,orderUntil:exam?600:900,place,simulator,script,
      audit,weather});
    episode.instruments=sample.rows;
    episode.meta.metresToWorld=world.site.city?.scale??1;
    episode.meta.weather=weather;
    episode.choices=audit.choices;
    if(exam)episode.audit=audit.result;
    writeFileSync(join(out,"drone-"+name+"-"+seed+".json.gz"),gzipSync(JSON.stringify(episode)),{flag:"wx"});
    console.log(name,seed,JSON.stringify(episode.audit??{orders:episode.choices.length}));
  }
}
