// Produce fresh one-second simulator telemetry, stripped of targets, jobs and planner hints.
import {randomInt} from "node:crypto";
import {readFileSync} from "node:fs";
import {droneWorld,recordDrones} from "./trip_record.js";
import {placeFor} from "./sky.js";

const manifest=JSON.parse(readFileSync(new URL("../assets/models/manifest.json",import.meta.url),"utf8"));
const kinds=["camp","valley","coast","spider","canyon","fields"];
function emitEpisode(kind,seed){
  const world=droneWorld({kind,seed,manifest,drones:4});
  let short=null,tick=0;
  const script=(fleet,t)=>{
    if(t+1e-9<tick){
      if(!short&&t+1e-9>=tick-.15)short=fleet.velocities[0];
      return;
    }
    const p=world.poses[0],v=fleet.velocities[0],s=short??v;
    console.log(JSON.stringify({source:kind+"-"+seed,t:tick,values:[p.x,p.y,p.z,v.x,v.y,v.z,s.x,s.y,s.z]}));
    short=null;
    tick++;
  };
  recordDrones(world,{seed,seconds:120,place:placeFor({kind},[],0),script,weather:true,capture:false});
}

if(process.argv.length===2){
  const seed=randomInt(2000000,2147483647);
  emitEpisode(kinds[randomInt(kinds.length)],seed);
}else{
  // Disjoint ranges give independent, repeatable episodes for development and evaluation.
  const [first,count]=process.argv.slice(2).map(Number);
  if(process.argv.length!==4||!Number.isSafeInteger(first)||first<1||!Number.isSafeInteger(count)||
      count<1||count>10000||first+count>2147483647)throw Error("Expected first seed and episode count");
  for(let i=0;i<count;i++)emitEpisode(kinds[i%kinds.length],first+i);
}
