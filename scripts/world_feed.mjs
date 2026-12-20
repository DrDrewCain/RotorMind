// New local fleet episodes. Pre-dispatch inputs and later outcomes travel separately.
import {readFileSync} from "node:fs";
import {droneWorld,recordDrones} from "./trip_record.js";
import {auditFleet} from "./flight_trials.mjs";
import {placeFor} from "./sky.js";
import {labelCells,parcels} from "./flight.js";

const manifest=JSON.parse(readFileSync(new URL("../assets/models/manifest.json",import.meta.url),"utf8"));
const kinds=["camp","coast","valley","fields","canyon","spider"];
const start=Number(process.argv[2]),count=Number(process.argv[3]);
if(!Number.isSafeInteger(start)||start<1||start>2000000000||!Number.isInteger(count)||count<1||count>128)
  throw Error("Expected a positive seed and a batch of up to 128 worlds");
function observe(seed){
  const kind=kinds[seed%kinds.length],weather=Boolean(Math.floor(seed/6)%2);
  const world=droneWorld({manifest,kind,seed,drones:4}),audit=auditFleet(world);
  const ep=recordDrones(world,{seed,seconds:60,orderUntil:8,weather,audit,
    script:fleet=>audit.tick(fleet),place:placeFor({kind},[],0)});
  const order=audit.choices[0],d=ep.decisions.find(decision=>decision.id===order?.id);
  if(!order||!d||order.options.length<2||Math.abs(d.at-order.at)>.001||!d.quote||!d.outcome?.delivered)
    return {seed,kind,eligible:false};
  const [a,b]=d.quote.legs;
  return {seed,kind,eligible:true,
    bids:order.options.map(o=>[o.seconds,o.energy,o.wind,o.load]),
    quote:[d.quote.seconds,d.quote.energy,a.length,b.length,Math.round(a.climb+b.climb),
      d.order.payload,weather?Math.round(d.air.windSpeed):0],
    selected:order.options.findIndex(o=>o.id===d.machine.id),
    result:[d.outcome.seconds,d.outcome.energy]};
}
const cells=parcels.map(([, ,id])=>labelCells(id).map(hex=>[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16))));
console.log(JSON.stringify({cells,worlds:Array.from({length:count},(_,i)=>observe(start+i))}));
