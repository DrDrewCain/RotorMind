import {signedArea,unitRing} from "./city_layer.js";
import {carve} from "./city_water.js";
import {KERB,kerbOpened,kerbRuns} from "./city_near.js";
import {drawnWidth,evenRows,isBikeLane,lengthsOf,rowsBetween} from "./city_ribbons.js";
import {MARKING,PAINT,TONE,paintLines,pathMarking,streetNetwork,streetStrips,streetTone} from "./street_paint.js";

export const DISTRICT_MAPS=Object.freeze({"4887398":Object.freeze({slug:"chicago-downtown",lat:41.883,lon:-87.6312,degree:111200,scale:.25})});
export const LEVELS=Object.freeze({drive:-.008,street:-.007,streetLine:-.006,lane:-.005,laneLine:-.004,crossing:-.003,stripe:-.002,part:0});

const LEVEL_OF={drive:"drive",road:"street",lane:"lane"},LEVEL_NAMES={drive:"Driveways",street:"Streets",streetLine:"Lane lines",lane:"Bike lanes",laneLine:"Bike lane lines",crossing:"Crossings",stripe:"Crossing stripes"};
const PART_LEVEL={symbol:"lane",cover:"street",drain:"street"};
const PLAIN={from:0,stretch:1},ROAD_REACH=8,SLIVER=1e-4,PAVED=TONE.paved.toString(16);
const hexOf=tone=>tone.toString(16).padStart(6,"0");
const paintHex=colour=>colour.map(v=>Math.round(255*v**(1/2.2)).toString(16).padStart(2,"0")).join("");
const rounded=v=>Math.round(v*1e5)/1e5;

export function fitted(frame,{lat,lon,degree,scale}){
  const north=degree*scale,east=north*Math.cos(lat*Math.PI/180);
  return ([x,z])=>{
    const [a,b]=frame.toLatLon(x,z);
    return [(b-lon)*east,(lat-a)*north];
  };
}

const quadsOf=rows=>rows.slice(1).map((row,i)=>[rows[i].left,row.left,row.right,rows[i].right]);

function stretchesOf(on,from,to){
  if(!on)return [[from,to]];
  const out=[];
  for(let k=Math.floor((from-on.to)/on.every);k*on.every+on.from<to;k++){
    const a=Math.max(from,k*on.every+on.from),b=Math.min(to,k*on.every+on.to);
    if(b-a>1e-6)out.push([a,b]);
  }
  return out;
}

function narrowed({along,left,right,reach},at,half,width){
  const share=metres=>Math.max(0,Math.min(1,.5+metres/(2*reach*width))),point=t=>left.map((v,k)=>right[k]+(v-right[k])*t);
  return {along,left:point(share(at+half)),right:point(share(at-half))};
}

export function stripeQuads({rows,marking,dash:{from,stretch}=PLAIN},scale){
  const metres=along=>(along-from)*stretch/scale,along=m=>from+m*scale/stretch,start=metres(rows[0].along),end=metres(rows.at(-1).along);
  return paintLines(marking).flatMap(({at,half,colour,on})=>stretchesOf(on,start,end)
    .flatMap(([a,b])=>quadsOf(rowsBetween(rows,along(a),along(b)).map(row=>narrowed(row,at,half,marking[1])))).map(ring=>({ring,colour})));
}

function crossingStrips({paths,scale}){
  return paths.filter(p=>p.c==="crossing"&&!p.t&&p.line.length>1).map(p=>({rows:evenRows(p.line,drawnWidth(p)/2),marking:pathMarking(p,drawnWidth(p)/scale)}));
}

function joinedTones(level,tones){
  if(!tones.size)return [];
  const names=[...tones.keys()],{pieces}=carve(names.map(rgb=>tones.get(rgb).map(ring=>[ring])),flags=>names[flags.indexOf(true)]);
  return [...Map.groupBy(pieces,piece=>piece.which)].map(([rgb,own])=>({name:rgb===PAVED?"Pedestrian streets":LEVEL_NAMES[level],rgb,level:LEVELS[level],
    polygons:own.map(({corners})=>corners.map(p=>p.map(rounded))).filter(ring=>Math.abs(signedArea(ring))>SLIVER)}));
}

function layerKeeper(place,touches){
  const levels=new Map(Object.keys(LEVEL_NAMES).map(level=>[level,new Map()]));
  return {
    add(level,rgb,rings){
      const kept=rings.map(ring=>ring.map(place)).filter(touches),tones=levels.get(level);
      if(kept.length)tones.set(rgb,[...tones.get(rgb)??[],...kept]);
    },
    all:()=>[...levels].flatMap(([level,tones])=>joinedTones(level,tones))
  };
}

function kerbLines(site,place,within){
  const area=site.city,{shapes}=streetNetwork(area),roads=[...area.roads,...area.paths.filter(isBikeLane)],scale=area.scale;
  const near=roads.filter(r=>!r.t&&r.line.length>1&&reaches(r.line.map(place),p=>within(p,ROAD_REACH)));
  const gaps=(site.streetParts??[]).flatMap(p=>p.kerb?[p.kerb]:[]).filter(({x,z})=>within(place([x,z])));
  return kerbRuns(near,scale,(x,z)=>within(place([x,z])),near,shapes).flatMap(run=>run.slice(1)
    .flatMap((q,i)=>kerbOpened(run[i],q,gaps,scale)).map(([a,b])=>[...place(a),...place(b)].map(rounded)));
}

function reaches(line,within){
  return line.slice(1).some(([bx,bz],i)=>{
    const [ax,az]=line[i],steps=Math.max(1,Math.ceil(lengthsOf([line[i],[bx,bz]])[1]));
    return Array.from({length:steps+1},(_,k)=>k/steps).some(t=>within([ax+(bx-ax)*t,az+(bz-az)*t]));
  });
}

function standsOff(boxes,ring){
  const xs=ring.map(p=>p[0]),zs=ring.map(p=>p[1]),[x0,x1,z0,z1]=[Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)];
  return boxes.every(([x,z,w,d])=>x0>=x+w/2||x1<=x-w/2||z0>=z+d/2||z1<=z-d/2);
}

function partsIn(site,place,within,boxes){
  return (site.streetParts??[]).flatMap(part=>{
    const [x,z]=place([part.x,part.z]),ring=unitRing({...part,x,z});
    if(!ring.every(p=>within(p))||!standsOff(boxes,ring))return [];
    return [{name:part.model,x,z,altitude:LEVELS[PART_LEVEL[part.kind]??"part"],scale:site.city.scale,turn:-part.yaw}];
  });
}

export function districtStreets(site,map,{width,depth,boxes}){
  const area=site.city,place=fitted(area.frame,map),within=([x,z],pad=0)=>Math.abs(x)<=width/2+pad&&Math.abs(z)<=depth/2+pad;
  const touches=ring=>[[0,width/2],[1,depth/2]].every(([k,edge])=>ring.some(p=>p[k]<edge)&&ring.some(p=>p[k]>-edge)),layers=layerKeeper(place,touches);
  const paint=(level,strip)=>{for(const [rgb,quads] of Map.groupBy(stripeQuads(strip,area.scale),q=>paintHex(q.colour)))layers.add(level,rgb,quads.map(q=>q.ring));};
  for(const strip of streetStrips(area)){
    layers.add(LEVEL_OF[strip.surface],hexOf(streetTone(strip.way)),quadsOf(strip.rows));
    if(strip.marking[0]>MARKING.none)paint(strip.surface==="lane"?"laneLine":"streetLine",strip);
  }
  for(const strip of crossingStrips(area)){
    layers.add("crossing",paintHex(PAINT.stripeDark),quadsOf(strip.rows));
    paint("stripe",strip);
  }
  return {surfaces:layers.all(),parts:partsIn(site,place,within,boxes),
    kerb:{rgb:hexOf(TONE.kerb),base:LEVELS.street,half:KERB.half*area.scale,height:KERB.height*area.scale,lines:kerbLines(site,place,within)}};
}
