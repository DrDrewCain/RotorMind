import {createHash} from "node:crypto";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname} from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import {droneWorld} from "./trip_record.js";
import {readCity} from "./city_file.js";
import {flownCost} from "./drone_paths.js";
import {windCost} from "./drone_wind.js";

const root=new URL("../",import.meta.url);
const BANDS=[[46,5,["fastest","cheapest","stepped"]],[60,5,["fastest"]],[90,5,["fastest"]]];

export function candidatesOf(table,index){
  const rowOf=(floorM,wallM)=>table.find(t=>t.ruled&&t.floorM===floorM&&t.wallM===wallM)?.rows[index];
  const seen=new Set(),out=[];
  for(const [floorM,wallM,kinds] of BANDS)for(const kind of kinds){
    const path=rowOf(floorM,wallM)?.[kind]?.path;
    const key=path&&JSON.stringify(path);
    if(!path||seen.has(key))continue;
    seen.add(key);out.push({name:kind+"@"+floorM,path});
  }
  return out;
}

export function sampledPoints(path,every){
  const out=[];
  for(let k=1;k<path.length;k++){
    const a=path[k-1],b=path[k],n=Math.max(1,Math.ceil(Math.hypot(b.x-a.x,b.y-a.y,b.z-a.z)/every));
    for(let s=0;s<n;s++)out.push({x:a.x+(b.x-a.x)*s/n,y:a.y+(b.y-a.y)*s/n,z:a.z+(b.z-a.z)*s/n});
  }
  out.push(path.at(-1));
  return out;
}

export function pickByMean(costs){
  let best=0;
  costs.forEach((c,k)=>{if(c<costs[best])best=k;});
  return best;
}

function mean(values){return values.reduce((t,v)=>t+v,0)/values.length;}

function bootstrap(values,draws=2000,seed=7){
  let s=seed;
  const next=()=>{s=(s*1103515245+12345)%2147483648;return s/2147483648;};
  const means=Array.from({length:draws},()=>mean(values.map(()=>values[Math.floor(next()*values.length)]))).sort((a,b)=>a-b);
  return {mean:mean(values),low:means[Math.floor(.025*draws)],high:means[Math.floor(.975*draws)]};
}

function windModel(kind,module,site,seed,heightAt){
  if(kind==="street"){
    const street=module.createStreetWind({site,seed,heightAt});
    return {at:(air,x,y,z,t)=>street.at(air,x,y,z,t),mean:(air,x,y,z)=>street.meanAt(air,x,y,z),
      gust:(air,x,y,z)=>street.gustAt(air,x,y,z).gust};
  }
  const field=module.createWindField({site,seed,heightAt}),perMetre=site.city?.scale??1;
  const toward=air=>{const [x,z]=air.windToward,l=Math.hypot(x,z);return [x/l,z/l];};
  return {at:(air,x,y,z,t)=>field.at(air,x,y,z,t),
    mean:(air,x,y,z)=>{const s=field.meanAt(air,x,y,z),[dx,dz]=toward(air);return {x:dx*s,y:0,z:dz*s};},
    gust:(air,x,y,z)=>field.gust(air,Math.max(0,y/perMetre))};
}

function priced(path,craft,windAt){
  return windCost(path,{...craft,windAt});
}

export function legOutcome({candidates,calmPick,craft,air,models,limit,pickSeeds,scoreSeeds,every}){
  const allowed=candidates.map(c=>sampledPoints(c.path,every).every(p=>models.mean.gust(air,p.x,p.y,p.z)<=limit));
  const open=candidates.map((_,k)=>k).filter(k=>allowed[k]);
  if(!open.length)return {grounded:true};
  const meanCost=open.map(k=>priced(candidates[k].path,craft,(x,y,z)=>models.mean.mean(air,x,y,z)));
  const opponent=open[pickByMean(meanCost.map(c=>c.wh))];
  const calm=allowed[calmPick]?calmPick:open[0];
  const realised=seeds=>seeds.map(seed=>open.map(k=>priced(candidates[k].path,craft,(x,y,z,t)=>models[seed].at(air,x,y,z,t))));
  const picking=realised(pickSeeds),scoring=realised(scoreSeeds);
  const chooser=open[pickByMean(open.map((_,j)=>mean(picking.map(row=>row[j].wh))))];
  const at=(row,k)=>row[open.indexOf(k)];
  return {grounded:false,refused:candidates.length-open.length,calm:candidates[calm].name,opponent:candidates[opponent].name,chooser:candidates[chooser].name,
    scores:scoring.map(row=>({calm:at(row,calm),opponent:at(row,opponent),chooser:at(row,chooser),hindsight:row.reduce((best,c)=>c.wh<best.wh?c:best,row[0])}))};
}

function summarise(results){
  const units=new Map();
  for(const r of results)if(!r.grounded)r.scores.forEach((s,k)=>{
    const key=r.weather+"|"+k,u=units.get(key)??{calm:0,opponent:0,chooser:0,hindsight:0,calmS:0,opponentS:0,chooserS:0,hindsightS:0};
    for(const side of ["calm","opponent","chooser","hindsight"]){u[side]+=s[side].wh;u[side+"S"]+=s[side].seconds;}
    units.set(key,u);
  });
  const list=[...units.values()],share=(a,b)=>list.map(u=>100*(u[a]-u[b])/u[a]);
  return {units:list.length,legs:results.length,grounded:results.filter(r=>r.grounded).length,
    searchCreditEnergy:bootstrap(share("calm","opponent")),searchCreditTime:bootstrap(share("calmS","opponentS")),
    luckFreeEnergy:bootstrap(share("opponent","chooser")),luckFreeTime:bootstrap(share("opponentS","chooserS")),
    hindsightBoundEnergy:bootstrap(share("opponent","hindsight")),hindsightBoundTime:bootstrap(share("opponentS","hindsightS")),
    choserDiffers:results.filter(r=>!r.grounded&&r.chooser!==r.opponent).length};
}

if(process.argv[1]===fileURLToPath(import.meta.url)){
  const flags=Object.fromEntries(process.argv.slice(2).map((a,k,all)=>a.startsWith("--")?[a.slice(2),all[k+1]]:null).filter(Boolean));
  const energy=await import(pathToFileURL(flags.energy).href),windPath=flags.wind,kind=flags.kind??"field";
  const module=await import(pathToFileURL(windPath).href);
  const table=JSON.parse(readFileSync(flags.table));
  const world=droneWorld({layer:readCity(flags.city),seed:1,manifest:JSON.parse(readFileSync(new URL("assets/models/manifest.json",root)))});
  const {space,site}=world,m=1/site.city.scale,density=energy.airDensity(15,0),L=energy.FLIGHT_LIMITS;
  const craft={power:airspeed=>energy.flightPower(energy.quad,{airspeed,payload:0,density}),cruise:L.cruise,climb:L.climb,descent:L.descent,topSpeed:energy.quad.topSpeed,speedUp:L.speedUp,braking:L.braking,metresPerUnit:m,step:Number(flags.step??1)};
  const pickSeeds=Array.from({length:Number(flags.pick??6)},(_,k)=>"pick"+k),scoreSeeds=Array.from({length:Number(flags.score??6)},(_,k)=>"score"+k);
  const models={mean:windModel(kind,module,site,"mean",space.height)};
  for(const seed of [...pickSeeds,...scoreSeeds])models[seed]=windModel(kind,module,site,seed,space.height);
  const speeds=(flags.speeds??"4,8,12").split(",").map(Number),directions=Number(flags.directions??4);
  const legs=table.table[0].rows.length,results=[];
  const speedsOnly={metresPerUnit:m,level:{speed:L.cruise,watts:0},up:{speed:L.climb,watts:0},down:{speed:L.descent,watts:0}};
  const calmPickOf=candidates=>pickByMean(candidates.map(c=>flownCost(c.path,speedsOnly,L).seconds));
  for(const speed of speeds)for(let d=0;d<directions;d++){
    const angle=2*Math.PI*d/directions,air={temperature:15,windSpeed:speed,windGust:1.6*speed,windToward:[Math.cos(angle),Math.sin(angle)]},weather=speed+"@"+Math.round(angle*180/Math.PI);
    for(let i=0;i<legs;i++){
      const candidates=candidatesOf(table.table,i);
      if(!candidates.length)continue;
      const calmPick=calmPickOf(candidates);
      results.push({weather,leg:i,...legOutcome({candidates,calmPick,craft,air,models,limit:energy.quad.windLimit,pickSeeds,scoreSeeds,every:25/m})});
    }
  }
  const summary=summarise(results);
  const out=flags.out??"data/q0-drone/wind-"+flags.city+"-"+kind+".json";
  mkdirSync(dirname(out),{recursive:true});
  writeFileSync(out,JSON.stringify({city:flags.city,kind,wind:{path:windPath,sha256:createHash("sha256").update(readFileSync(windPath)).digest("hex")},speeds,directions,pickSeeds,scoreSeeds,summary,results}));
  console.log(JSON.stringify(summary));
}
