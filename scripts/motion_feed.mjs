// Produce fresh one-second simulator telemetry, stripped of targets, jobs and planner hints.
import {randomInt} from "node:crypto";
import {readFileSync} from "node:fs";
import {droneWorld,recordDrones} from "./trip_record.js";
import {placeFor} from "./sky.js";

const manifest=JSON.parse(readFileSync(new URL("../assets/models/manifest.json",import.meta.url),"utf8"));
const kinds=["camp","valley","coast","spider","canyon","fields"];
const seed=randomInt(2000000,2147483647),kind=kinds[randomInt(kinds.length)];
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
