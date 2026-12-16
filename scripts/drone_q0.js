import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {droneWorld} from "./trip_record.js";
import {flightPlan} from "./flight.js";
import {readCity} from "./city_file.js";
import {heightGrid,searchPath,pathCost,overTheTop} from "./drone_paths.js";

const root=new URL("../",import.meta.url);
const readJson=path=>JSON.parse(readFileSync(new URL(path,root)));

export function dronePrices(energy,{payload=0,temperature=15}={}){
  const {quad,flightPower,airDensity,FLIGHT_LIMITS}=energy,density=airDensity(temperature,0);
  const watts=airspeed=>flightPower(quad,{airspeed,payload,density});
  return {level:{speed:FLIGHT_LIMITS.cruise,watts:watts({x:FLIGHT_LIMITS.cruise,y:0,z:0})},
    up:{speed:FLIGHT_LIMITS.climb,watts:watts({x:0,y:FLIGHT_LIMITS.climb,z:0})},
    down:{speed:FLIGHT_LIMITS.descent,watts:watts({x:0,y:0,z:0})}};
}

function plannerCruise(space,from,to){
  try{return flightPlan(space,from,to)[0]?.end.y??Math.max(from.y,to.y);}
  catch{return null;}
}

const wattHours=cost=>cost&&{...cost,wh:cost.joules/3600};

export function legReport(world,leg,prices,{cell=2,levels=1,margin=40}){
  const {space,site}=world,from=leg.track[0],to=leg.quotePath.at(-1);
  const length=Math.hypot(to.x-from.x,to.z-from.z),pad=Math.max(margin,.6*length),[x0,x1,z0,z1]=site.extent;
  const box={x0:Math.max(x0,Math.min(from.x,to.x)-pad),x1:Math.min(x1,Math.max(from.x,to.x)+pad),z0:Math.max(z0,Math.min(from.z,to.z)-pad),z1:Math.min(z1,Math.max(from.z,to.z)+pad)};
  const began=performance.now();
  const grid=heightGrid({height:space.height,inside:(x,z)=>x>=x0&&x<=x1&&z>=z0&&z<=z1},box,cell);
  const gridMs=performance.now()-began,ceiling=site.ceiling;
  const cruise=plannerCruise(space,from,to);
  const planner=cruise===null?null:wattHours(pathCost(overTheTop(from,to,cruise),prices));
  const fastest=searchPath(grid,from,to,prices,"seconds",{levels,ceiling});
  const cheapest=searchPath(grid,from,to,prices,"joules",{levels,ceiling});
  const summary=found=>found?.cost?{...wattHours(found.cost),ms:found.ms,expanded:found.expanded,top:Math.max(...found.path.map(p=>p.y)),path:found.path}:null;
  return {trip:leg.trip,leg:leg.leg,lengthMetres:length*prices.metresPerUnit,plannerTop:cruise,planner,fastest:summary(fastest),cheapest:summary(cheapest),gridMs,cells:grid.nx*grid.nz};
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  const energyPath=flags.energy,legs=JSON.parse(readFileSync(flags.legs)),out=flags.out??"data/q0-drone/chicago-legs.json";
  const energy=await import(pathToFileURL(energyPath).href);
  const world=droneWorld({layer:readCity(legs.world),seed:legs.seed,manifest:readJson("assets/models/manifest.json")});
  const payload=Number(flags.payload??0),prices={...dronePrices(energy,{payload}),metresPerUnit:1/world.site.city.scale};
  const reports=legs.legs.map(leg=>legReport(world,leg,prices,{}));
  mkdirSync(dirname(out),{recursive:true});
  writeFileSync(out,JSON.stringify({energy:{path:energyPath,sha256:createHash("sha256").update(readFileSync(energyPath)).digest("hex")},payload,prices,legs:reports},null,1));
  const ok=reports.filter(r=>r.planner&&r.fastest&&r.cheapest),sum=(key,part)=>ok.reduce((t,r)=>t+r[key][part],0);
  console.log(JSON.stringify({legs:reports.length,compared:ok.length,noPlannerPath:reports.filter(r=>!r.planner).length,
    planner:{seconds:sum("planner","seconds"),wh:sum("planner","wh")},fastest:{seconds:sum("fastest","seconds"),wh:sum("fastest","wh")},cheapest:{seconds:sum("cheapest","seconds"),wh:sum("cheapest","wh")},
    searchMs:ok.reduce((t,r)=>t+r.fastest.ms+r.cheapest.ms+r.gridMs,0)}));
}
