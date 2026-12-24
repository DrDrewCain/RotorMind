import {gridAt,gridMax,insideRings,pathRuns,unitRing} from "./city_layer.js";
import {edgeIndex} from "./city_water.js";
import {KERB_CLASSES,onGround} from "./city_near.js";
import {crossingStreets,drawnWidth,isBikeLane,isDriveway,isPavedStreet,laneRuns,lengthsOf,pointAt,segmentNormal,streetsNear} from "./city_ribbons.js";
import {MARKING,bikeLaneRuns,lanesAcross,streetNetwork} from "./street_paint.js";
import {facing,keptClear,spotKeeper} from "./city_props.js";

export const STREET_PARTS=Object.freeze({separator:"street_lane_separator",symbol:"street_bicycle_symbol",ramp:"street_dropped_kerb",
  apron:"street_driveway_apron",drain:"street_kerb_drain",cover:"street_manhole_cover"});
export const PART_RULES=Object.freeze({
  separator:{every:6,clear:3,off:.13,room:[.12,3],along:.94},
  symbol:{after:3,least:9,lane:1.8},
  ramp:{across:.5},
  apron:{across:.97,drive:[3.3,4.9]},
  drain:{every:60,first:12,clear:1,kerb:3},
  cover:{every:80,first:20,clear:1.2,road:5}
});
const STONE_M=.17,KERB_TRUE_M=.12,FOOT_GAP_M=.3,LOOK_M=8,WAY_GAP_M=.05,STRAIGHT=.995;

const isStreet=way=>!isDriveway(way)&&!isBikeLane(way)&&!isPavedStreet(way);
const kerbed=way=>onGround(way)&&KERB_CLASSES.has(way.c);
const lineGap=([ax,az],[bx,bz],x,z)=>{
  const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz||1)));
  return Math.hypot(x-ax-t*dx,z-az-t*dz);
};

function waysAround(index,{x,z},reach){
  const near=[...streetsNear(index,[x-reach,z-reach],[x+reach,z+reach])].map(s=>({...s,gap:lineGap(s.from,s.to,x,z)-s.half})).filter(s=>s.gap<reach);
  return {near,
    gap:counts=>{
      const met=near.filter(s=>counts(s.way));
      return ([px,pz])=>met.reduce((least,{from,to,half})=>Math.min(least,lineGap(from,to,px,pz)-half),reach);
    }};
}

const corners=unit=>[...unitRing(unit),[unit.x,unit.z]];
const everyWay=()=>true;

function groundRules(site){
  const area=site.city,{world,scale:s}=area,{shapes,streets}=streetNetwork(area),kept=keptClear(site),keeper=spotKeeper();
  const walks=crossingStreets(area.paths.filter(p=>!p.t&&p.line.length>1&&!isBikeLane(p)));
  const open=unit=>{
    const ring=unitRing(unit),xs=ring.map(p=>p[0]),zs=ring.map(p=>p[1]),[x0,x1,z0,z1]=[Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)];
    return gridMax(world.heights,x0,x1,z0,z1)===0&&!kept.some(k=>x0<k[1]&&x1>k[0]&&z0<k[3]&&z1>k[2])
      &&ring.every(([x,z])=>insideRings([area.outline],x,z)&&!gridAt(world.water,x,z));
  };
  const reachOf=unit=>Math.hypot(unit.w,unit.d)/2;
  return {area,s,shapes,streets,
    joined:way=>[way,...shapes.get(way)?.joins??[]],
    ways:spot=>waysAround(streets,spot,LOOK_M*s),walkGap:unit=>waysAround(walks,unit,LOOK_M*s).gap(everyWay),
    settle:unit=>{
      if(!keeper.free(unit.x,unit.z,reachOf(unit))||!open(unit))return [];
      keeper.add(unit.x,unit.z,reachOf(unit));
      return [unit];
    }};
}

function sized(kind,shelf,s,at){
  const model=STREET_PARTS[kind],{box:[w,d,h],files}=shelf(model);
  return {model,files,on:"street",kind,base:0,w:w*s,d:d*s,h:h*s,...at};
}

const isStraight=(line,lengths,a,b)=>{const p=pointAt(line,lengths,a),q=pointAt(line,lengths,b);return Math.hypot(q.x-p.x,q.z-p.z)>=STRAIGHT*(b-a);};

const crowded=(gap,unit,clear)=>corners(unit).some(p=>gap(p)<clear);

function levelLanes({area,shapes}){
  return [...shapes.keys()].filter(way=>isBikeLane(way)&&!way.b).filter(way=>{const runs=pathRuns(area,way);return runs.length===1&&runs[0].y.every(y=>y===0);})
    .map(way=>({way,lengths:lengthsOf(way.line),runs:bikeLaneRuns(area,way,way.line).filter(run=>run.marking[0]===MARKING.lane)}));
}

function startsHere(ground,way,run){
  const [first]=way.line;
  return run.from>0||!ground.shapes.get(way).joins.some(j=>[j.line[0],j.line.at(-1)].some(p=>p[0]===first[0]&&p[1]===first[1]));
}

function symbols(ground,lanes,shelf){
  const {s}=ground,{after,least,lane}=PART_RULES.symbol;
  return lanes.filter(({way})=>drawnWidth(way)>=lane*s).flatMap(({way,lengths,runs})=>runs.filter(run=>run.to-run.from>=least*s&&startsHere(ground,way,run)).flatMap(run=>{
    const unit=sized("symbol",shelf,s,{}),at=run.from+after*s+unit.d/2,{x,z,dx,dz}=pointAt(way.line,lengths,at);
    Object.assign(unit,{x,z,yaw:facing(dx,dz)});
    if(!isStraight(way.line,lengths,at-unit.d/2,at+unit.d/2)||crowded(ground.walkGap(unit),unit,FOOT_GAP_M*s))return [];
    return ground.settle(unit);
  }));
}

function facesStreet(near,lane,{x,z,dx,dz},[least,most]){
  return near.some(({way,from,to,half})=>{
    if(!isStreet(way)||!onGround(way))return false;
    const gap=lineGap(from,to,x,z)-half,[nx,nz]=segmentNormal(from,to);
    return gap>=least&&gap<=most&&gap<lineGap(from,to,lane.x,lane.z)-half&&Math.abs(dx*nz-dz*nx)>=PART_RULES.separator.along;
  });
}

function separators(ground,lanes,shelf){
  const {s}=ground,{every,clear,off,room}=PART_RULES.separator;
  return lanes.flatMap(({way,lengths,runs})=>{
    const place=(at,side)=>{
      const p=pointAt(way.line,lengths,at),unit=sized("separator",shelf,s,{}),out=side*(drawnWidth(way)/2+off*s+unit.d/2);
      Object.assign(unit,{x:p.x-p.dz*out,z:p.z+p.dx*out,yaw:facing(-p.dz*side,p.dx*side)});
      const {near,gap}=ground.ways(unit),edge={...p,x:unit.x-p.dz*side*unit.d/2,z:unit.z+p.dx*side*unit.d/2};
      if(!facesStreet(near,p,edge,room.map(v=>v*s))||crowded(gap(w=>!isDriveway(w)),unit,WAY_GAP_M*s))return [];
      if(crowded(gap(isDriveway),unit,clear*s)||crowded(ground.walkGap(unit),unit,FOOT_GAP_M*s))return [];
      return ground.settle(unit);
    };
    return runs.flatMap(({from,to})=>{
      const count=Math.floor((to-from-2*clear*s)/(every*s));
      return Array.from({length:Math.max(0,count)},(_,k)=>from+(clear+every*(k+.5))*s).flatMap(at=>[...place(at,-1),...place(at,1)]);
    });
  });
}

function kerbEdges({shapes}){
  return edgeIndex([...shapes].filter(([way])=>kerbed(way)).flatMap(([way,{rows}])=>rows.slice(1).flatMap((row,i)=>
    [["left",1],["right",-1]].map(([side,out])=>({way,out,from:rows[i][side],to:row[side]})))));
}

function kerbCuts(index,line){
  const out=[];
  for(let i=1;i<line.length;i++){
    const [[ax,az],[bx,bz]]=[line[i-1],line[i]],ex=bx-ax,ez=bz-az,length=Math.hypot(ex,ez);
    if(length<1e-9)continue;
    for(const {way,out:side,from,to} of streetsNear({...index,widest:0},line[i-1],line[i])){
      const fx=to[0]-from[0],fz=to[1]-from[1],across=ex*fz-ez*fx;
      if(Math.abs(across)<1e-12)continue;
      const t=((from[0]-ax)*fz-(from[1]-az)*fx)/across,u=((from[0]-ax)*ez-(from[1]-az)*ex)/across;
      if(t<0||t>=1||u<0||u>=1)continue;
      const [nx,nz]=segmentNormal(from,to).map(v=>v*side);
      out.push({way,x:ax+ex*t,z:az+ez*t,nx,nz,across:Math.abs(ex*nx+ez*nz)/length});
    }
  }
  return out;
}

function onKerb(ground,kind,shelf,spot,{ignore=null,clear=FOOT_GAP_M,kerb=0}={}){
  const {s}=ground,unit=sized(kind,shelf,s,{}),own=ground.joined(spot.way),toRoad=kind==="drain"?-1:1,out=toRoad*(unit.d/2-STONE_M/2*s);
  Object.assign(unit,{x:spot.x+spot.nx*out,z:spot.z+spot.nz*out,yaw:facing(spot.nx,spot.nz),kerb:{x:spot.x,z:spot.z,nx:spot.nx,nz:spot.nz,half:unit.w/2}});
  const half=Math.max(unit.w/2,kerb*s),ends=[-1,0,1].map(k=>[spot.x-spot.nz*k*half,spot.z+spot.nx*k*half]);
  const {gap}=ground.ways(unit),ownGap=gap(w=>own.includes(w)),otherGap=gap(w=>!own.includes(w)&&w!==ignore);
  if(ends.some(p=>Math.abs(ownGap(p))>KERB_TRUE_M*s||otherGap(p)<clear*s)||crowded(otherGap,unit,WAY_GAP_M*s))return [];
  return [unit];
}

function aprons(ground,edges,shelf){
  const {s,shapes}=ground,{across,drive:[least,most]}=PART_RULES.apron;
  return [...shapes.keys()].filter(way=>isDriveway(way)&&onGround(way)&&!way.s&&drawnWidth(way)>=least*s&&drawnWidth(way)<=most*s)
    .flatMap(way=>kerbCuts(edges,way.line).filter(cut=>cut.across>=across&&(cut.way.l??0)===(way.l??0)).flatMap(cut=>onKerb(ground,"apron",shelf,cut,{ignore:way}).flatMap(ground.settle)));
}

function ramps(ground,edges,shelf){
  return ground.area.paths.filter(p=>p.c==="crossing"&&onGround(p)).flatMap(p=>kerbCuts(edges,p.line).filter(cut=>cut.across>=PART_RULES.ramp.across)
    .flatMap(cut=>onKerb(ground,"ramp",shelf,cut).flatMap(ground.settle)));
}

function drains(ground,shelf){
  const {s,shapes}=ground,{every,first,clear,kerb}=PART_RULES.drain;
  return [...shapes].filter(([way])=>kerbed(way)).flatMap(([way,{rows}])=>[["left",1],["right",-1]].flatMap(([side,out])=>{
    const line=rows.map(row=>row[side]),lengths=lengthsOf(line),spots=[];
    for(let at=first*s;at<lengths.at(-1)-first*s/2;at+=every*s){
      const {x,z,dx,dz}=pointAt(line,lengths,at);
      spots.push({way,x,z,nx:-dz*out,nz:dx*out});
    }
    return spots.flatMap(spot=>onKerb(ground,"drain",shelf,spot,{clear,kerb})).filter(unit=>!crowded(ground.walkGap(unit),unit,clear*s)).flatMap(ground.settle);
  }));
}

function laneCentre(width){
  const lanes=lanesAcross(width),lane=width/lanes;
  return lanes<2?width/4:lane*(Math.floor(lanes/2)+.5)-width/2;
}

function covers(ground,shelf){
  const {s,shapes,streets}=ground,{every,first,clear,road}=PART_RULES.cover;
  return [...shapes.keys()].filter(way=>kerbed(way)&&!way.s&&drawnWidth(way)>=road*s).flatMap(way=>{
    const own=ground.joined(way),lengths=lengthsOf(way.line),aside=laneCentre(drawnWidth(way)/s)*s;
    return laneRuns(way.line,streets,s,w=>!own.includes(w)).filter(run=>!run.crossing).flatMap(run=>{
      const out=[];
      for(let at=run.from+first*s;at<run.to-first*s/2;at+=every*s){
        const p=pointAt(way.line,lengths,at),unit=sized("cover",shelf,s,{x:p.x-p.dz*aside,z:p.z+p.dx*aside,yaw:facing(-p.dz,p.dx)});
        const others=ground.ways(unit).gap(w=>!own.includes(w));
        if(!crowded(others,unit,clear*s)&&!crowded(ground.walkGap(unit),unit,clear*s))out.push(...ground.settle(unit));
      }
      return out;
    });
  });
}

function partShelf(manifest){
  const entries=new Map(manifest.models.map(m=>[m.name,m]));
  if(!Object.values(STREET_PARTS).every(name=>entries.has(name)))return null;
  return name=>{const {box,file,far}=entries.get(name);return {box,files:{near:file,far:far?.file??file}};};
}

function partsOf(site,shelf){
  const ground=groundRules(site),edges=kerbEdges(ground),lanes=levelLanes(ground);
  return [...aprons(ground,edges,shelf),...ramps(ground,edges,shelf),...symbols(ground,lanes,shelf),...separators(ground,lanes,shelf),...drains(ground,shelf),...covers(ground,shelf)];
}

export function placeStreetParts(site,manifest){
  const shelf=site.city&&!Object.hasOwn(site,"streetParts")&&manifest?.models?partShelf(manifest):null;
  if(!shelf)return site;
  let parts=null;
  Object.defineProperty(site,"streetParts",{get:()=>parts??=partsOf(site,shelf),enumerable:false});
  return site;
}
