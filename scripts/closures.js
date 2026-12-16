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
  return [direction,name,suffix].filter(Boolean).join(" ").toLowerCase().split(/\s+/).filter(Boolean).map(word=>SPELLED[word.replace(/\.$/,"")]??word).join(" ");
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
