export function parseCsv(text){
  const records=[];
  let field="",fields=[],quoted=false;
  for(let k=0;k<text.length;k++){
    const c=text[k];
    if(quoted){
      if(c==='"'&&text[k+1]==='"'){field+='"';k++;}
      else if(c==='"')quoted=false;
      else field+=c;
      continue;
    }
    if(c==='"')quoted=true;
    else if(c===","){fields.push(field);field="";}
    else if(c==="\n"||c==="\r"){
      if(c==="\r"&&text[k+1]==="\n")k++;
      fields.push(field);field="";
      if(fields.some(f=>f!==""))records.push(fields);
      fields=[];
    }
    else field+=c;
  }
  if(field!==""||fields.length){fields.push(field);if(fields.some(f=>f!==""))records.push(fields);}
  const [names,...rows]=records;
  return rows.map(values=>Object.fromEntries(names.map((name,k)=>[name,values[k]??""])));
}

const DEAD=/cancel|withdr|denied|deny|reject/i;
const FIRST_DAY="2015-01-01",LAST_DAY="2026-12-31";

function reasonLeftOut(row){
  if(!row.applicationissueddate)return "notIssued";
  if(DEAD.test(row.applicationstatus)||DEAD.test(row.currentmilestone))return "cancelled";
  if(!row.applicationstartdate||!row.applicationenddate)return "noDates";
  if(row.applicationenddate<row.applicationstartdate)return "endBeforeStart";
  const day=row.applicationstartdate.slice(0,10);
  if(day<FIRST_DAY||day>LAST_DAY)return "outsideYears";
  return null;
}

export function keptRows(rows){
  const left={notIssued:0,cancelled:0,noDates:0,endBeforeStart:0,outsideYears:0},kept=[];
  for(const row of rows){
    const reason=reasonLeftOut(row);
    if(reason)left[reason]++;
    else kept.push(row);
  }
  return {kept,left};
}

export function fieldValues(rows,name){
  const counts=new Map();
  for(const row of rows)counts.set(row[name],(counts.get(row[name])??0)+1);
  return [...counts.entries()].sort((a,b)=>b[1]-a[1]||String(a[0]).localeCompare(String(b[0])));
}

const SPELLED=Object.freeze({n:"north",s:"south",e:"east",w:"west",st:"street",ave:"avenue",av:"avenue",blvd:"boulevard",dr:"drive",pl:"place",ct:"court",rd:"road",
  pkwy:"parkway",ter:"terrace",hwy:"highway",ln:"lane",sq:"square",plz:"plaza",cir:"circle",expy:"expressway"});

export function streetKey(direction,name,suffix){
  return [direction,name,suffix].filter(Boolean).join(" ").toLowerCase().replaceAll(".","").split(/\s+/).filter(Boolean).map(word=>SPELLED[word]??word).join(" ");
}

export function streetIndex(edges){
  const grouped=new Map();
  for(const e of edges){
    if(e.kind!=="road"||!e.name)continue;
    const key=streetKey(null,e.name,null);
    if(!grouped.has(key))grouped.set(key,[]);
    for(let k=1;k<e.points.length;k++)grouped.get(key).push([e.points[k-1],e.points[k]]);
  }
  return new Map([...grouped].map(([key,segments])=>[key,streetOf(key,segments)]));
}

function streetOf(key,segments){
  let sx=0,sz=0,sl=0;
  for(const [a,b] of segments){const l=Math.hypot(b[0]-a[0],b[1]-a[1]);sx+=(a[0]+b[0])/2*l;sz+=(a[1]+b[1])/2*l;sl+=l;}
  const origin=[sx/(sl||1),sz/(sl||1)];
  let xx=0,xz=0,zz=0;
  for(const [a,b] of segments){
    const l=Math.hypot(b[0]-a[0],b[1]-a[1]),dx=(b[0]-a[0])/(l||1),dz=(b[1]-a[1])/(l||1);
    xx+=dx*dx*l;xz+=dx*dz*l;zz+=dz*dz*l;
  }
  const angle=Math.atan2(2*xz,xx-zz)/2,axis=[Math.cos(angle),Math.sin(angle)];
  return {key,segments,origin,axis,northSouth:Math.abs(axis[1])>Math.abs(axis[0])};
}

export function onStreet(street,x,z){
  let best={distance:Infinity,x,z};
  for(const [a,b] of street.segments){
    const dx=b[0]-a[0],dz=b[1]-a[1],l2=dx*dx+dz*dz,t=l2?Math.max(0,Math.min(1,((x-a[0])*dx+(z-a[1])*dz)/l2)):0;
    const cx=a[0]+dx*t,cz=a[1]+dz*t,d=Math.hypot(x-cx,z-cz);
    if(d<best.distance)best={distance:d,x:cx,z:cz};
  }
  const place=(best.x-street.origin[0])*street.axis[0]+(best.z-street.origin[1])*street.axis[1];
  const even=street.northSouth?x<best.x:z<best.z;
  return {...best,place,side:even?"even":"odd"};
}

export function numberedPlaces(starts){
  const byStreet=new Map();
  for(const {key,number,place} of starts){
    if(!byStreet.has(key))byStreet.set(key,new Map());
    const numbers=byStreet.get(key);
    if(!numbers.has(number))numbers.set(number,[]);
    numbers.get(number).push(place);
  }
  const median=values=>{const s=[...values].sort((a,b)=>a-b);return s[Math.floor((s.length-1)/2)];};
  return new Map([...byStreet].map(([key,numbers])=>[key,[...numbers].map(([n,places])=>[n,median(places)]).sort((a,b)=>a[0]-b[0])]));
}

export function placeOfNumber(pairs,number,{window=100}={}){
  const exact=pairs.find(([n])=>n===number);
  if(exact)return exact[1];
  const below=pairs.filter(([n])=>n<number).at(-1),above=pairs.find(([n])=>n>number);
  if(!below||!above)return null;
  if(number-below[0]>window&&above[0]-number>window)return null;
  return below[1]+(above[1]-below[1])*(number-below[0])/(above[0]-below[0]);
}

export function sideOf(from,to){
  if(from%2!==to%2)return "both";
  return from%2===0?"even":"odd";
}

const METRES_PER_MILE=1609.344,PER_MILE=800,LOOP_PER_MILE=1200,ROOSEVELT=1200;

function milesFrom(northSouth,direction,number){
  if(!northSouth||direction!=="S")return number/PER_MILE;
  return number<=ROOSEVELT?number/LOOP_PER_MILE:1+(number-ROOSEVELT)/PER_MILE;
}

export function gridPoint({northSouth,direction,number,zero,unitsPerMetre}){
  const away=milesFrom(northSouth,direction,number)*METRES_PER_MILE*unitsPerMetre;
  if(northSouth)return {x:zero.x,z:zero.z+(direction==="S"?away:-away)};
  return {x:zero.x+(direction==="E"?away:-away),z:zero.z};
}

const FAR_M=30;

export function placeRow(row,{streets,pairsOf,toWorld,unitsPerMetre,zero}){
  const key=streetKey(row.direction,row.streetname,row.suffix),street=streets.get(key);
  if(!street)return {failed:"noStreet",key};
  const from=Number.parseInt(row.streetnumberfrom,10),to=Number.parseInt(row.streetnumberto,10);
  if(!Number.isFinite(from)||!Number.isFinite(to))return {failed:"noNumbers",key};
  const lat=Number.parseFloat(row.latitude),lon=Number.parseFloat(row.longitude);
  if(!Number.isFinite(lat)||!Number.isFinite(lon))return {failed:"noPoint",key};
  const [x,z]=toWorld(lat,lon),start=onStreet(street,x,z);
  if(start.distance/unitsPerMetre>FAR_M)return {failed:"farFromStreet",key,metres:start.distance/unitsPerMetre};
  const side=sideOf(from,to);
  if(from===to)return {key,side,from:start.place,to:start.place,grid:false};
  const numbered=placeOfNumber(pairsOf(key),to);
  if(numbered!==null)return {key,side,from:start.place,to:numbered,grid:false};
  const corner=gridPoint({northSouth:street.northSouth,direction:(row.direction??"").toUpperCase(),number:to,zero,unitsPerMetre});
  return {key,side,from:start.place,to:onStreet(street,corner.x,corner.z).place,grid:true};
}

function lanePlaces(street,points){
  return points.map(([x,z])=>onStreet(street,x,z));
}

function covers(places,low,high){
  const ps=places.map(p=>p.place);
  return Math.max(...ps)>=low-1e-9&&Math.min(...ps)<=high+1e-9;
}

function sideMatches(places,side){
  return side==="both"||places.every(p=>p.side===side);
}

export function pavementsAlong(edges,street,side,place0,place1,{reach}){
  const low=Math.min(place0,place1),high=Math.max(place0,place1),found=[];
  edges.forEach((e,edge)=>{
    const named=e.kind==="road"&&e.name&&streetKey(null,e.name,null)===street.key;
    if(!named&&e.kind==="road")return;
    e.lanes.forEach((variants,dir)=>{
      if(!e.valid[dir])return;
      const places=lanePlaces(street,variants[0]);
      if(!named&&places.some(p=>p.distance>reach))return;
      if(covers(places,low,high)&&sideMatches(places,side))found.push({edge,dir});
    });
  });
  return found;
}

function gridZero(streets){
  const mean=(keys,axis)=>{
    const values=keys.flatMap(key=>(streets.get(key)?.segments??[]).flatMap(([a,b])=>[a[axis],b[axis]]));
    return values.reduce((t,v)=>t+v,0)/values.length;
  };
  return {x:mean(["north state street","south state street"],0),z:mean(["west madison street","east madison street"],1)};
}

function standingIn(row,year){
  return row.applicationstartdate.slice(0,4)<=year&&row.applicationenddate.slice(0,4)>=year;
}

export function placementReport(rows,{streets,netEdges,toWorld,unitsPerMetre,year="2025",kind="Sidewalk"}){
  const {kept,left}=keptRows(rows),zero=gridZero(streets);
  const starts=[];
  for(const row of kept){
    const street=streets.get(streetKey(row.direction,row.streetname,row.suffix)),number=Number.parseInt(row.streetnumberfrom,10);
    const lat=Number.parseFloat(row.latitude),lon=Number.parseFloat(row.longitude);
    if(!street||!Number.isFinite(number)||!Number.isFinite(lat)||!Number.isFinite(lon))continue;
    const [x,z]=toWorld(lat,lon),at=onStreet(street,x,z);
    if(at.distance/unitsPerMetre<=FAR_M)starts.push({key:street.key,number,place:at.place});
  }
  const pairs=numberedPlaces(starts),world={streets,pairsOf:key=>pairs.get(key)??[],toWorld,unitsPerMetre,zero};
  const chosen=kept.filter(r=>r.streetclosure===kind&&standingIn(r,year));
  const placed=chosen.map(row=>{
    const where=placeRow(row,world);
    if(where.failed)return {row,...where};
    const pavements=pavementsAlong(netEdges,streets.get(where.key),where.side,where.from,where.to,{reach:15*unitsPerMetre});
    return pavements.length?{row,...where,pavements}:{row,...where,failed:"noPavement"};
  });
  const tally=key=>Object.fromEntries(fieldValues(placed.map(p=>({v:p[key]??"placed"})),"v"));
  return {kept:kept.length,left,chosen:chosen.length,outcomes:tally("failed"),grid:placed.filter(p=>!p.failed&&p.grid).length,
    unmatched:fieldValues(placed.filter(p=>p.failed==="noStreet").map(p=>({k:p.key})),"k"),
    farMetres:placed.filter(p=>p.failed==="farFromStreet").map(p=>Math.round(p.metres)).sort((a,b)=>a-b),
    placed:placed.filter(p=>!p.failed)};
}

function daysOf(year){
  const out=[];
  for(let t=Date.UTC(Number(year),0,1);new Date(t).getUTCFullYear()===Number(year);t+=86400000)out.push(new Date(t).toISOString().slice(0,10));
  return out;
}

export function closureDays(placed,year){
  const spans=placed.map(({row})=>({start:row.applicationstartdate.slice(0,10),end:row.applicationenddate.slice(0,10),known:row.applicationprocesseddate.slice(0,10)}));
  const all=daysOf(year).map(day=>{
    const standing=spans.filter(s=>s.start<=day&&day<=s.end);
    return {day,standing:standing.length,unknown:standing.filter(s=>s.known>day).length,unknownNextMorning:standing.filter(s=>s.known>=day).length};
  });
  const worst=all.reduce((best,d)=>d.unknown>best.unknown?d:best,all[0]);
  return {all,worst};
}
