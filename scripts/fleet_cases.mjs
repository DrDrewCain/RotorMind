// Evaluate the local flight weights on independent short simulated fleet episodes.
import {readFileSync,appendFileSync,writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {droneWorld,recordDrones} from "./trip_record.js";
import {auditFleet,instruments} from "./flight_trials.mjs";
import {flightModel,direction} from "./flight_forecast.js";
import {placeFor} from "./sky.js";
import {labelCells,readLabel,parcels} from "./flight.js";
import {rng} from "./living_world.js";

const [mode,output,offset,count,binary]=process.argv.slice(2);
const first=Number(offset),size=Number(count);
if(!["fleet","labels"].includes(mode)||!output||!Number.isSafeInteger(first)||first<0||
   !Number.isSafeInteger(size)||size<1||first+size>1000000)throw Error("Expected mode, output, offset and size");
const bytes=mode==="fleet"?readFileSync(binary):null;
const predict=bytes?flightModel(Uint8Array.from(bytes).buffer):null;
const manifest=mode==="fleet"?JSON.parse(readFileSync(new URL("../assets/models/manifest.json",import.meta.url))):null;
const digest=bytes?createHash("sha256").update(bytes).digest("hex"):null;
const kinds=["camp","valley","coast","spider","canyon","fields"];

function mission(seed){
  const random=rng(seed),kind=kinds[seed%kinds.length],weather=random()<.5,drones=2+Math.floor(random()*3);
  const world=droneWorld({kind,seed,manifest,drones});
  const audit=auditFleet(world),sensors=instruments(world);
  const script=(fleet,t)=>{sensors.tick(fleet,t);audit.tick(fleet);};
  const ep=recordDrones(world,{seed,seconds:45,orderUntil:8,weather,audit,script,place:placeFor({kind},[],0)});
  // Follow one aircraft selected before observing outcomes. All aircraft count in the safety audit.
  const key="D"+(1+Math.floor(random()*drones)),telemetry=ep.tracks[key];
  let idle=0;
  const rows=telemetry.map((r,t)=>{
    const s=sensors.rows[key][t],all=Object.values(sensors.rows).map(row=>row[t]);
    idle=all.some(row=>row[4])?0:Math.min(6,idle+1);
    const winches=all.map(row=>row[3]);
    return {position:r.slice(1,4),velocity:r.slice(5,8),charge:r[8],target:r[10]==null?null:r.slice(10),
      instruments:[...s.slice(0,9),idle/6,all.filter(row=>row[5]).length/drones,Math.max(...winches),Math.min(...winches),...s.slice(9)]};
  });
  const scores={};
  function score(group,hit,near){
    const c=scores[group]??=[0,0,0];
    c[0]++;c[1]+=Number(hit);c[2]+=Number(near);
  }
  for(let t=1;t+1<rows.length;t++){
    const r=rows[t],p=predict(rows[t-1],r,1),actual=rows[t+1],a=direction(actual.velocity),old=direction(r.velocity);
    const near=Math.hypot(...actual.position.map((x,i)=>x-r.position[i]-p.displacement[i]))<=1;
    score("all",a===p.action,near);
    if(a)score("moving",a===p.action,near);
    if(old!==a){
      score("changed",a===p.action,near);
      score(!old?"starting":!a?"stopping":"turning",a===p.action,near);
    }
  }
  return {kind,weather,drones,key,scores,audit:audit.result,orders:audit.choices,decisions:ep.decisions.map(d=>({
    id:d.id,at:d.at,vehicle:d.machine.id,quote:d.quote,payload:d.order.payload,wind:d.air.windSpeed,
    outcome:d.outcome?.delivered?[d.outcome.seconds,d.outcome.energy]:null}))};
}

function label(seed){
  const random=rng(seed),id=parcels[seed%6][2],side=3+Math.floor(random()*5);
  const invalid=random()<.25,offset=Math.floor(random()*3)-1,noise=8+random()*58;
  const frame=new Uint8ClampedArray(160*96*4),cells=labelCells(id);
  const corrupt=7+Math.floor(random()*4);
  if(invalid)cells[corrupt]=cells[corrupt]==="#ffffff"?"#050505":"#ffffff";
  for(let y=0;y<6*side;y++)for(let x=0;x<6*side;x++){
    const cell=parseInt(cells[Math.floor(y/side)*6+Math.floor(x/side)].slice(1),16);
    const base=4*((48-3*side+y)*160+80-3*side+x+offset);
    for(let k=0;k<3;k++)frame[base+k]=((cell>>(16-8*k))&255)+(random()*2-1)*noise;
    frame[base+3]=255;
  }
  return {id,invalid,offset,side,noise,observed:readLabel(frame,160,96)?.id??null};
}

writeFileSync(output,"",{flag:"wx"});
for(let i=first;i<first+size;i++){
  const seed=1000000+i;
  let result;
  try{result=mode==="fleet"?mission(seed):label(seed);}
  catch(error){result={error:String(error)};}
  appendFileSync(output,JSON.stringify({mode,seed,digest,...result})+"\n");
  if(result.error&&i-first<3)console.error(result.error);
}
