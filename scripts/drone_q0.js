import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {droneWorld} from "./trip_record.js";
import {flightPlan} from "./flight.js";
import {hoverOver} from "./delivery.js";
import {readCity} from "./city_file.js";
import {heightGrid,searchPath,flownCost,overTheTop,slicedSearch,steppedLine,turnPath} from "./drone_paths.js";

const root=new URL("../",import.meta.url);
const readJson=path=>JSON.parse(readFileSync(new URL(path,root)));
export const TODAY_WALL_UNITS=.45,TODAY_ROOF_UNITS=.5,CEILING_RULE_M=122,FRAME_MS=1000/60;

export function roofLift(roofM,metresPerUnit){
  return Math.max(0,roofM/metresPerUnit-TODAY_ROOF_UNITS);
}

export function dronePrices(energy,{payload=0,temperature=15}={}){
  const {quad,flightPower,airDensity,FLIGHT_LIMITS}=energy,density=airDensity(temperature,0);
  const watts=airspeed=>flightPower(quad,{airspeed,payload,density});
  return {level:{speed:FLIGHT_LIMITS.cruise,watts:watts({x:FLIGHT_LIMITS.cruise,y:0,z:0})},
    up:{speed:FLIGHT_LIMITS.climb,watts:watts({x:0,y:FLIGHT_LIMITS.climb,z:0})},
    down:{speed:FLIGHT_LIMITS.descent,watts:watts({x:0,y:0,z:0})},
    speedUp:FLIGHT_LIMITS.speedUp,braking:FLIGHT_LIMITS.braking};
}

function tracedLegs(file){
  return file.legs.map(leg=>({name:leg.trip+"/"+leg.leg,from:leg.track[0],to:leg.quotePath.at(-1)}));
}

function drawnLegs(world){
  const {space,site}=world,at=p=>hoverOver(space,p.set??p);
  const pickups=site.points.filter(p=>p.role==="pickup"),drops=site.points.filter(p=>p.role==="drop");
  return [...pickups.map(p=>({name:"home/"+p.name,from:space.home,to:at(p)})),
    ...pickups.flatMap(p=>drops.map(d=>({name:p.name+"/"+d.name,from:at(p),to:at(d)})))];
}

function todayCruise(space,from,to){
  try{return flightPlan(space,from,to)[0]?.end.y??Math.max(from.y,to.y);}catch{return null;}
}

function lineTop(grid,from,to){
  const n=Math.ceil(Math.hypot(to.x-from.x,to.z-from.z)/(grid.cell/4))+1;
  let top=-Infinity;
  for(let s=0;s<=n;s++)top=Math.max(top,grid.topAt(from.x+(to.x-from.x)*s/n,from.z+(to.z-from.z)*s/n));
  return top;
}

function breaksCeiling(path,grid){
  const [,a,b]=path,n=Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)/(grid.cell/4))+1;
  for(let s=0;s<=n;s++){
    const [i,j]=grid.cellOf(a.x+(b.x-a.x)*s/n,a.z+(b.z-a.z)*s/n);
    if(a.y>grid.roof[j*grid.nx+i]+1e-9)return true;
  }
  return false;
}

export function pickLegs(legs,{only,skip}={}){
  const names=text=>text===undefined?null:text.split("|");
  const wanted=names(only),dropped=names(skip)??[];
  const missing=(wanted??[]).concat(dropped).filter(name=>!legs.some(l=>l.name===name));
  if(missing.length)throw new Error("no such leg: "+missing.join(", "));
  return legs.filter(l=>(!wanted||wanted.includes(l.name))&&!dropped.includes(l.name));
}

export function referenceGap(rows,{worst=5}={}){
  const share=(a,b)=>a/b-1,middle=values=>{const s=[...values].sort((a,b)=>a-b);return s.length?s[Math.floor(s.length/2)]:null;};
  const legs=rows.filter(r=>r.option0&&r.reference).map(r=>({name:r.name,option0:r.option0,best:r.reference.seconds<r.option0.seconds?r.reference:r.option0,worse:r.reference.seconds>r.option0.seconds}));
  const perLeg=legs.map(l=>({name:l.name,seconds:share(l.option0.seconds,l.best.seconds),wh:share(l.option0.wh,l.best.wh)}));
  const total=key=>share(legs.reduce((t,l)=>t+l.option0[key],0),legs.reduce((t,l)=>t+l.best[key],0));
  return {legs:legs.length,perLeg,
    median:{seconds:middle(perLeg.map(l=>l.seconds)),wh:middle(perLeg.map(l=>l.wh))},
    worst:[...perLeg].sort((a,b)=>b.seconds-a.seconds).slice(0,worst),
    referenceWorse:legs.filter(l=>l.worse).length,
    total:{seconds:total("seconds"),wh:total("wh")}};
}

export function legRules(world,leg,prices,{floorM,wallM,roofM=wallM,ruled,cell=2,levels=1,margin=40,slice=false,units=4000,reference=false}){
  const {space,site}=world,m=prices.metresPerUnit,{from,to}=leg,[x0,x1,z0,z1]=site.extent;
  const length=Math.hypot(to.x-from.x,to.z-from.z),pad=Math.max(margin,.6*length);
  const box={x0:Math.max(x0,Math.min(from.x,to.x)-pad),x1:Math.min(x1,Math.max(from.x,to.x)+pad),z0:Math.max(z0,Math.min(from.z,to.z)-pad),z1:Math.min(z1,Math.max(from.z,to.z)+pad)};
  const wall=Math.max(0,wallM/m-TODAY_WALL_UNITS),lift=roofLift(roofM,m),floor=floorM/m;
  const view={height:space.height,inside:(x,z)=>x>=x0&&x<=x1&&z>=z0&&z<=z1,
    ...(ruled?{roofAt:site.city.roofAt,ceilingRule:{allowed:CEILING_RULE_M/m,radius:CEILING_RULE_M/m-2*site.city.world.heights.cell,highest:site.ceiling}}:{})};
  const began=performance.now(),grid=heightGrid(view,box,cell,{wall,lift}),gridMs=performance.now()-began;
  const options={levels,ceiling:site.ceiling,floor};
  const fly=path=>path&&{...flownCost(path,prices,prices),top:Math.max(...path.map(p=>p.y))*m};
  const cruise=todayCruise(space,from,to),clearTop=lineTop(grid,from,to);
  const today=cruise===null?null:overTheTop(from,to,Math.max(cruise,floor));
  const planned=cruise===null?null:overTheTop(from,to,Math.max(cruise,floor,clearTop));
  const fastest=searchPath(grid,from,to,prices,"seconds",options),cheapest=searchPath(grid,from,to,prices,"joules",options);
  const sliced=slice?slicedSearch(view,box,cell,from,to,prices,"seconds",{...options,wall,lift,units}):null;
  const stepped=steppedLine(grid,from,to,options);
  const turned=reference?turnPath(grid,from,to,prices,"seconds",{...options,speedUp:prices.speedUp,braking:prices.braking}):null;
  const [si,sj]=grid.cellOf(from.x,from.z),[gi,gj]=grid.cellOf(to.x,to.z);
  const padTop=Math.max(grid.topAlong(from,grid.centre(si,sj)),grid.topAlong(grid.centre(gi,gj),to))*m;
  const flown={fastest:fly(fastest.path),cheapest:fly(cheapest.path),stepped:stepped&&fly(stepped.path)};
  const ranked=Object.entries(flown).filter(([,v])=>v).sort((a,b)=>a[1].seconds-b[1].seconds);
  const searched=ranked.filter(([k])=>k!=="stepped");
  return {name:leg.name,lengthMetres:length*m,padTop,
    stepped:flown.stepped&&{...flown.stepped,path:stepped.path},
    option0:ranked[0]&&{...ranked[0][1],from:ranked[0][0]},
    searchBest:searched[0]&&{...searched[0][1],from:searched[0][0]},
    planner:planned&&{...fly(planned),breaksCeiling:breaksCeiling(planned,grid)},
    today:today&&{...fly(today),raisedMetres:(planned[1].y-today[1].y)*m},
    fastest:fastest.path&&{...flown.fastest,ms:fastest.ms+gridMs,expanded:fastest.expanded,path:fastest.path},
    cheapest:cheapest.path&&{...flown.cheapest,ms:cheapest.ms+gridMs,path:cheapest.path},
    sliced:sliced&&{steps:sliced.slices,units:sliced.units,sliceMs:sliced.sliceMs,totalMs:sliced.totalMs,simulatedSeconds:sliced.slices/60},
    reference:turned?.path?{...fly(turned.path),expanded:turned.expanded,path:turned.path}:null,
    sharedClimbSeconds:Math.max(0,floorM-from.y*m)/prices.up.speed};
}

function slicedSummary(ok){
  const med=values=>{const s=[...values].sort((a,b)=>a-b);return s[Math.floor(s.length/2)];};
  const times=ok.flatMap(r=>r.sliced.sliceMs).sort((a,b)=>a-b);
  return {sliceMs:{p95:times[Math.floor(.95*times.length)],p99:times[Math.floor(.99*times.length)],max:times.at(-1)},
    steps:{median:med(ok.map(r=>r.sliced.steps)),max:Math.max(...ok.map(r=>r.sliced.steps))},
    simulatedSeconds:{median:med(ok.map(r=>r.sliced.simulatedSeconds)),max:Math.max(...ok.map(r=>r.sliced.simulatedSeconds))},
    units:{median:med(ok.map(r=>r.sliced.units)),max:Math.max(...ok.map(r=>r.sliced.units))},
    wholeMs:{median:med(ok.map(r=>r.sliced.totalMs)),max:Math.max(...ok.map(r=>r.sliced.totalMs))},
    sharedClimbSeconds:med(ok.map(r=>r.sharedClimbSeconds))};
}

const FLOORS=[0,46,60,90,120],WALLS=[TODAY_WALL_UNITS*4,5,10];

function summarise(rows,t){
  const ok=rows.filter(r=>r.planner&&r.fastest&&r.cheapest),sum=(k,p)=>ok.reduce((t,r)=>t+r[k][p],0);
  const med=values=>{const s=[...values].sort((a,b)=>a-b);return s.length?s[Math.floor(s.length/2)]:null;};
  return {legs:rows.length,compared:ok.length,unreachable:rows.length-ok.length,plannerBreaksCeiling:ok.filter(r=>r.planner.breaksCeiling).length,
    planner:{seconds:sum("planner","seconds"),wh:sum("planner","wh"),top:med(ok.map(r=>r.planner.top))},
    today:{seconds:sum("today","seconds"),wh:sum("today","wh"),top:med(ok.map(r=>r.today.top)),raised:ok.filter(r=>r.today.raisedMetres>1e-6).length,raisedMedian:med(ok.filter(r=>r.today.raisedMetres>1e-6).map(r=>r.today.raisedMetres))},
    fastest:{seconds:sum("fastest","seconds"),wh:sum("fastest","wh"),top:med(ok.map(r=>r.fastest.top)),turns:med(ok.map(r=>r.fastest.turns))},
    cheapest:{seconds:sum("cheapest","seconds"),wh:sum("cheapest","wh")},
    option0:{seconds:sum("option0","seconds"),wh:sum("option0","wh"),from:Object.fromEntries(["fastest","cheapest","stepped"].map(k=>[k,ok.filter(r=>r.option0.from===k).length]))},
    stepped:{legs:ok.filter(r=>r.stepped).length,seconds:ok.filter(r=>r.stepped).reduce((t,r)=>t+r.stepped.seconds,0),wh:ok.filter(r=>r.stepped).reduce((t,r)=>t+r.stepped.wh,0),top:med(ok.filter(r=>r.stepped).map(r=>r.stepped.top))},
    padForced:ok.filter(r=>r.fastest.top>t.floorM+8&&r.padTop>=r.fastest.top-4-1e-9).length,
    climbSeconds:{min:Math.min(...ok.map(r=>r.sharedClimbSeconds)),median:med(ok.map(r=>r.sharedClimbSeconds))},
    searchMs:{median:med(ok.map(r=>r.fastest.ms)),max:Math.max(0,...ok.map(r=>r.fastest.ms))},
    sliced:ok[0]?.sliced?slicedSummary(ok):null};
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  const energyPath=flags.energy,city=flags.city??"chicago-downtown";
  const floors=(flags.floors??FLOORS.join(",")).split(",").map(Number),walls=(flags.walls??WALLS.join(",")).split(",").map(Number),plain=flags.plain==="1";
  const out=flags.out??"data/q0-drone/"+city+"-rules-f"+floors.join("_")+"-w"+walls.join("_")+(plain?"-plain":"")+".json";
  const energy=await import(pathToFileURL(energyPath).href);
  const world=droneWorld({layer:readCity(city),seed:Number(flags.seed??1),manifest:readJson("assets/models/manifest.json")});
  const prices={...dronePrices(energy,{payload:Number(flags.payload??0)}),metresPerUnit:1/world.site.city.scale};
  const legs=pickLegs(flags.legs?tracedLegs(JSON.parse(readFileSync(flags.legs))):drawnLegs(world),{only:flags.only,skip:flags.skip});
  const headline={floorM:46,wallM:Number(flags.wall??5),ruled:true},units=Number(flags.units??4000),roof=flags.roof===undefined?{}:{roofM:Number(flags.roof)};
  const configs=[...(plain?[{floorM:0,wallM:WALLS[0],ruled:false,...roof}]:[]),...floors.flatMap(floorM=>walls.map(wallM=>({floorM,wallM,ruled:true,...roof})))];
  const table=configs.map(c=>{
    const isHeadline=c.floorM===headline.floorM&&c.wallM===headline.wallM&&c.ruled;
    const rows=legs.map(leg=>legRules(world,leg,prices,{...c,slice:isHeadline,units,reference:isHeadline&&flags.reference==="1"}));
    return {...c,headline:isHeadline,summary:summarise(rows,c),rows};
  });
  mkdirSync(dirname(out),{recursive:true});
  writeFileSync(out,JSON.stringify({city,energy:{path:energyPath,sha256:createHash("sha256").update(readFileSync(energyPath)).digest("hex")},prices,table},null,1));
  for(const t of table)console.log(JSON.stringify({floor:t.floorM,wall:t.wallM,ruled:t.ruled,...t.summary}));
  for(const t of table.filter(t=>t.rows.some(r=>r.reference)))console.log(JSON.stringify({reference:referenceGap(t.rows,{worst:8})}));
  console.error("seconds "+(performance.now()/1000).toFixed(1));
}
