import {seeded,insideRings,gridAt,gridMax,fillRings,drawnSolids,signedArea,footprintArea,unitRing} from "./city_layer.js";
import {rotorOf} from "./model_loader.js";
import {roofHeight,ROOF_COVERS} from "./city_roofs.js";

const SEGMENT_CELL=8,LINE_REACH=4,SPOT_CELL=4,KEEP=Object.freeze({start:12,charger:4,point:4,crate:2,zone:1});
const KERB=Object.freeze({step:7,setback:.5,least:5}),PATH_GAP_M=.3,ROAD_GAP_M=.25,ROOF_EDGE_M=.7,WALL_REACH_M=16,HEADROOM_M=2.2,LANE_GAP_M=Object.freeze({river:14,other:6});
const SPAN_M=Object.freeze([6.5,9.2]),ARM_OUT_M=1.1,FOOT_M=.7;
const TRIES=60,NEAR_BIAS=[.35,1.3];

const rule=(on,cap,gap,...models)=>models.map(model=>({model,on,cap,gap}));
const wall=(lift,cap,gap,model)=>({model,on:"wall",cap,gap,lift});

export const PROP_RULES=Object.freeze([
  {model:"craft_helipad",on:"roof",cap:26,gap:60,whole:true},
  ...rule("roof",30,60,"rooftop_water_tank"),
  ...rule("roof",36,45,"rooftop_solar_array","rooftop_barrel_light"),
  ...rule("roof",20,90,"rooftop_dish","rooftop_cell_panels","rooftop_garden"),
  ...rule("roof",8,200,"rooftop_lattice_mast","rooftop_window_davit","rooftop_greenhouse","rooftop_beehives"),
  {model:"rooftop_chimney_stack",on:"roof",cap:40,gap:25,under:18},
  wall(2.4,60,14,"rooftop_shop_awning"),wall(3.4,24,45,"rooftop_fire_escape"),wall(3.8,60,12,"rooftop_balcony"),wall(3.2,24,30,"rooftop_bay_window"),
  ...rule("kerb",14,70,"craft_rover_six","craft_rover_barrel","craft_rover_tower","craft_robot_dog"),
  ...rule("kerb",10,90,"craft_rover_tracked","craft_cargo_pod"),
  ...rule("yard",8,60,"craft_warehouse_tug","craft_arm_rover","craft_shelf_lifter"),
  ...rule("kerb",30,35,"traffic_bicycle","traffic_moped"),
  ...rule("kerb",16,60,"traffic_cargo_bike","traffic_motorbike"),
  ...rule("kerb",8,120,"traffic_food_truck","traffic_sweeper"),
  ...rule("yard",6,120,"traffic_tanker"),
  ...rule("depot",6,16,"traffic_tram"),
  ...rule("plaza",6,150,"street_fountain","street_statue"),
  ...rule("plaza",10,60,"street_flagpole","street_ring_bench","street_kiosk"),
  ...rule("plaza",16,14,"street_market_stall"),
  ...rule("plaza",28,8,"street_cafe_set","street_parasol_table"),
  ...rule("arm",16,120,"street_signal_mast"),
  ...rule("span",8,260,"street_sign_gantry"),
  ...rule("kerb",24,90,"street_bus_shelter"),
  ...rule("kerb",10,160,"street_parcel_lockers"),
  ...rule("kerb",40,45,"street_slat_bench","street_litter_bin","street_flower_planter","street_bowl_planter"),
  ...rule("kerb",30,60,"street_hydrant","street_cycle_rack","street_chain_bollards","street_utility_cabinet"),
  ...rule("kerb",18,90,"street_post_box","street_phone_box","street_ev_charger","street_pay_station","street_finger_post","street_info_totem"),
  ...rule("playground",16,14,"leisure_play_tower","leisure_swings","leisure_climbing_dome","leisure_roundabout","leisure_seesaw"),
  ...rule("park",8,200,"leisure_gazebo"),
  ...rule("park",30,18,"leisure_picnic_table"),
  ...rule("park",12,60,"leisure_table_tennis"),
  ...rule("bank",24,20,"leisure_rowing_boat"),
  ...rule("bank",14,30,"leisure_canal_boat","leisure_motor_launch"),
  ...rule("open",10,60,"leisure_sailing_yacht","leisure_pedal_boat"),
  ...rule("open",8,120,"leisure_channel_buoy"),
  ...rule("tower",4,90,"works_tower_crane"),
  ...rule("works",10,30,"works_cabin","works_excavator","works_mixer","works_generator"),
  ...rule("works",6,60,"works_roller","works_light_tower","works_skip"),
  wall(0,12,90,"works_scaffold"),
  ...rule("kerb",10,140,"works_skip","works_generator"),
  ...rule("kerb",5,260,"works_light_tower","works_roller","works_mixer","works_excavator","works_cabin"),
  ...rule("kerb",12,120,"street_recycling_bank","street_drinking_fountain","street_clock"),
  {model:"rooftop_dormer",on:"slope",cap:60,gap:5},
  {model:"rooftop_chimney_stack",on:"ridge",cap:60,gap:18}
]);

export const PAD_CRAFT=Object.freeze(["craft_cargo_helicopter","craft_tilt_rotor","craft_octo_coaxial","craft_fixed_wing","craft_tandem_copter",
  "craft_hexa_lifter","craft_tailsitter","craft_ducted_quad","craft_quad_courier"]);
export const PLANT_MODELS=Object.freeze(["rooftop_condensers","rooftop_turbine_vents","rooftop_pyramid_light","rooftop_air_handler",
  "rooftop_cooling_tower","rooftop_stair_head","rooftop_lift_room","rooftop_chiller"]);

function segmentsOf(lists){
  const cells=new Map();
  for(const {line,half} of lists)for(let i=1;i<line.length;i++){
    const [ax,az]=line[i-1],[bx,bz]=line[i],pad=half+LINE_REACH,item=[ax,az,bx,bz,half];
    const i0=Math.floor((Math.min(ax,bx)-pad)/SEGMENT_CELL),i1=Math.floor((Math.max(ax,bx)+pad)/SEGMENT_CELL);
    const j0=Math.floor((Math.min(az,bz)-pad)/SEGMENT_CELL),j1=Math.floor((Math.max(az,bz)+pad)/SEGMENT_CELL);
    for(let a=i0;a<=i1;a++)for(let b=j0;b<=j1;b++){
      const key=a+":"+b;
      if(!cells.has(key))cells.set(key,[]);
      cells.get(key).push(item);
    }
  }
  return cells;
}

function lineGap(cells,x,z){
  let least=LINE_REACH;
  for(const [ax,az,bx,bz,half] of cells.get(Math.floor(x/SEGMENT_CELL)+":"+Math.floor(z/SEGMENT_CELL))??[]){
    const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz||1)));
    least=Math.min(least,Math.hypot(x-ax-t*dx,z-az-t*dz)-half);
  }
  return least;
}

export function spotKeeper(){
  const cells=new Map(),keyOf=(x,z)=>Math.floor(x/SPOT_CELL)+":"+Math.floor(z/SPOT_CELL);
  const add=(x,z,r)=>{
    const key=keyOf(x,z);
    if(!cells.has(key))cells.set(key,[]);
    cells.get(key).push([x,z,r]);
  };
  const free=(x,z,r)=>{
    const reach=Math.ceil((r+SPOT_CELL*1.5)/SPOT_CELL),i=Math.floor(x/SPOT_CELL),j=Math.floor(z/SPOT_CELL);
    for(let a=-reach;a<=reach;a++)for(let b=-reach;b<=reach;b++)
      for(const [px,pz,pr] of cells.get((i+a)+":"+(j+b))??[])if(Math.hypot(px-x,pz-z)<pr+r)return false;
    return true;
  };
  return {add,free};
}

export function keptClear(site){
  const boxes=[],around=([x,z,w,d],pad)=>boxes.push([x-w/2-pad,x+w/2+pad,z-d/2-pad,z+d/2+pad]);
  const special=new Map();
  for(const charger of site.chargers??[]){
    special.set(charger.box,KEEP.charger);
    for(const bay of charger.bays)around([bay.x,bay.z,0,0],KEEP.charger);
  }
  for(const point of site.points??[]){
    special.set(point.box,KEEP.point);
    around([point.set?.x??point.x,point.set?.z??point.z,0,0],KEEP.point);
  }
  site.boxes.forEach((box,i)=>around(box,special.get(i)??KEEP.crate));
  for(const {rect:[x0,x1,z0,z1]} of site.zones??[])around([(x0+x1)/2,(z0+z1)/2,x1-x0,z1-z0],KEEP.zone);
  around([site.start[0],site.start[1],0,0],KEEP.start);
  return boxes;
}

function probesOf(unit){
  const ring=unitRing(unit);
  return [...ring,...ring.map((p,i)=>[(p[0]+ring[(i+1)%4][0])/2,(p[1]+ring[(i+1)%4][1])/2]),[unit.x,unit.z]];
}

function boundsOf(ring){
  const xs=ring.map(p=>p[0]),zs=ring.map(p=>p[1]);
  return [Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)];
}

const heightOver=(world,ring)=>{const [x0,x1,z0,z1]=boundsOf(ring);return gridMax(world.heights,x0,x1,z0,z1);};

function solidIndex(solids){
  const cells=new Map(),cellOf=v=>Math.floor(v/SEGMENT_CELL);
  for(const {rings} of solids){
    const [x0,x1,z0,z1]=boundsOf(rings[0]);
    for(let i=cellOf(x0);i<=cellOf(x1);i++)for(let j=cellOf(z0);j<=cellOf(z1);j++){
      const key=i+":"+j;
      if(!cells.has(key))cells.set(key,[]);
      cells.get(key).push(rings);
    }
  }
  return (x,z)=>(cells.get(cellOf(x)+":"+cellOf(z))??[]).some(rings=>insideRings(rings,x,z));
}

function kerbSpots(area){
  const s=area.scale,out=[];
  for(const r of area.roads){
    if(r.t||r.b||r.w<KERB.least*s)continue;
    let carry=KERB.step*s*.5;
    for(let i=1;i<r.line.length;i++){
      const [px,pz]=r.line[i-1],[qx,qz]=r.line[i],length=Math.hypot(qx-px,qz-pz);
      if(length<1e-6)continue;
      const ux=(qx-px)/length,uz=(qz-pz)/length;
      for(;carry<length;carry+=KERB.step*s)for(const side of [-1,1])
        out.push({x:px+ux*carry-uz*side*r.w/2,z:pz+uz*carry+ux*side*r.w/2,nx:-uz*side,nz:ux*side});
      carry-=length;
    }
  }
  return out;
}

function spanSpots(area){
  const s=area.scale,out=[];
  for(const r of area.roads){
    if(r.t||r.b||r.w<SPAN_M[0]*s||r.w>SPAN_M[1]*s)continue;
    for(let i=1;i<r.line.length;i++){
      const [px,pz]=r.line[i-1],[qx,qz]=r.line[i],length=Math.hypot(qx-px,qz-pz);
      if(length>=16*s)out.push({x:(px+qx)/2,z:(pz+qz)/2,turn:Math.atan2(qz-pz,qx-px)+Math.PI/2});
    }
  }
  return out;
}

export function feetOf({on,x,z,yaw,w,...unit},scale){
  const foot=u=>({...unit,on,yaw,w:FOOT_M*scale,d:FOOT_M*scale,x:x+u*Math.cos(yaw),z:z+u*Math.sin(yaw)}),end=w/2-FOOT_M*scale/2;
  return on==="span"?[foot(-end),foot(end)]:[foot(-end)];
}

function groundSpots(patches,random,each){
  return patches.flatMap(({rings})=>{
    const [x0,x1,z0,z1]=boundsOf(rings[0]),count=Math.min(24,Math.max(2,Math.round(footprintArea(rings)/each))),out=[];
    for(let k=0;k<count*2;k++){
      const x=x0+random()*(x1-x0),z=z0+random()*(z1-z0);
      if(insideRings(rings,x,z))out.push({x,z,turn:Math.floor(random()*8)*Math.PI/4,rings});
    }
    return out;
  });
}

function longestEdge(ring){
  let best=[0,0];
  for(let i=0;i<ring.length;i++){
    const [px,pz]=ring[i],[qx,qz]=ring[(i+1)%ring.length],length=Math.hypot(qx-px,qz-pz);
    if(length>best[0])best=[length,Math.atan2(qz-pz,qx-px)];
  }
  return best[1];
}

const DORMER=Object.freeze({front:1.05,back:1.66,wall:1.25,ridge:1.86,tail:2.05,side:.85});
const flat=f=>!f.rs||f.rs==="flat";

const topOf=f=>f.roof?f.roof.deck:flat(f)?f.rings:null;

function roofSpots(solids,random,scale){
  return solids.filter(f=>topOf(f)&&f.h>=5*scale&&footprintArea(topOf(f))>=40*scale*scale).flatMap(f=>{
    const rings=topOf(f),[x0,x1,z0,z1]=boundsOf(rings[0]),yaw=longestEdge(rings[0]),out=[];
    for(let k=0;k<12&&out.length<4;k++){
      const x=k?x0+random()*(x1-x0):(x0+x1)/2,z=k?z0+random()*(z1-z0):(z0+z1)/2;
      if(insideRings(rings,x,z))out.push({x,z,turn:yaw+Math.floor(random()*2)*Math.PI,rings,base:f.h,whole:!f.roof});
    }
    return out;
  });
}

function slopeSpots(solids,scale){
  return solids.filter(f=>f.roof&&ROOF_COVERS[f.roof.cover]==="tile"&&f.roof.top-f.roof.eave>=2*scale).flatMap(({roof})=>roof.walls.flatMap(({from:[px,pz],to:[qx,qz]})=>{
    const length=Math.hypot(qx-px,qz-pz),ux=(qx-px)/length,uz=(qz-pz)/length,count=Math.floor((length-1.5*scale)/(4*scale)),out=[];
    for(let k=0;k<count;k++){
      const at=length*(k+.5)/count,x=px+ux*at+uz*DORMER.back*scale,z=pz+uz*at-ux*DORMER.back*scale;
      const foot=roofHeight(roof,x-uz*DORMER.front*scale,z+ux*DORMER.front*scale);
      if(foot!==null)out.push({x,z,turn:facing(uz,-ux),roof,base:foot-.05*scale});
    }
    return out;
  }));
}

function ridgeSpots(solids,scale){
  return solids.filter(f=>f.roof&&!f.roof.deck&&f.roof.kind!=="dome"&&f.h>=5*scale&&footprintArea(f.rings)>=40*scale*scale).map(({roof})=>{
    const yaw=longestEdge(roof.rings[0]),[mx,mz]=roof.rings[0].reduce(([a,b],[x,z],_,l)=>[a+x/l.length,b+z/l.length],[0,0]);
    const reach=.15*Math.max(...roof.walls.map(({from,to})=>Math.hypot(to[0]-from[0],to[1]-from[1])));
    return {x:mx+Math.cos(yaw)*reach,z:mz+Math.sin(yaw)*reach,turn:yaw+Math.PI/2,roof,base:0};
  });
}

function seatOf(on,unit,{roof}){
  if(on!=="ridge")return unit.base;
  return Math.min(...unitRing(unit).map(([x,z])=>roofHeight(roof,x,z)??-Infinity))-.01;
}

function wallSpots(solids,scale){
  return solids.filter(f=>!(f.mh>0)&&f.h>=4*scale).flatMap(f=>{
    const ring=f.rings[0],out=[];
    for(let i=0;i<ring.length;i++){
      const [px,pz]=ring[i],[qx,qz]=ring[(i+1)%ring.length],length=Math.hypot(qx-px,qz-pz);
      if(length<4.5*scale)continue;
      const x=(px+qx)/2,z=(pz+qz)/2,ux=(qx-px)/length,uz=(qz-pz)/length;
      const side=insideRings(f.rings,x-uz*.05,z+ux*.05)?-1:1;
      out.push({x,z,nx:-uz*side,nz:ux*side,length,top:f.roof?.eave??f.h});
    }
    return out;
  });
}

function bankSpots(area){
  const s=area.scale,out=[];
  for(const {rings} of area.water){
    if(footprintArea(rings)<900*s*s)continue;
    for(const [k,ring] of rings.entries())for(let i=0,side=(signedArea(ring)>0)===(k===0)?1:-1;i<ring.length;i++){
      const [px,pz]=ring[i],[qx,qz]=ring[(i+1)%ring.length],length=Math.hypot(qx-px,qz-pz);
      if(length<8*s)continue;
      const ux=(qx-px)/length,uz=(qz-pz)/length;
      for(let at=length/2%(14*s)+2*s;at<length-3*s;at+=14*s){
        out.push({x:px+ux*at,z:pz+uz*at,nx:-uz*side,nz:ux*side,rings});
      }
    }
  }
  return out;
}

function settings(area,world,random){
  const s=area.scale,of=(list,...kinds)=>list.filter(p=>kinds.includes(p.k)),{outlines,parts}=drawnSolids(area,area.hidden);
  const solids=[...outlines,...parts],m2=s*s,made=new Map();
  const makers={
    kerb:()=>kerbSpots(area),
    arm:()=>kerbSpots(area),
    span:()=>spanSpots(area),
    plaza:()=>groundSpots(of(area.surfaces,"plaza"),random,120*m2),
    park:()=>groundSpots(of(area.green,"park","garden","grass"),random,500*m2),
    playground:()=>groundSpots(of(area.green,"playground"),random,60*m2),
    depot:()=>groundSpots(of(area.land,"railway"),random,200*m2),
    tower:()=>made.get("works")??groundSpots(of(area.land,"construction"),random,150*m2),
    works:()=>groundSpots(of(area.land,"construction"),random,150*m2),
    yard:()=>groundSpots([...of(area.land,"industrial","commercial","retail","railway"),...of(area.surfaces,"plaza")],random,300*m2),
    open:()=>groundSpots(area.water.filter(w=>footprintArea(w.rings)>=6000*m2),random,1500*m2),
    bank:()=>bankSpots(area),
    roof:()=>roofSpots(solids,random,s),
    slope:()=>slopeSpots(solids,s),
    ridge:()=>ridgeSpots(solids,s),
    wall:()=>wallSpots(solids,s)
  };
  return on=>{
    if(!made.has(on))made.set(on,makers[on]());
    return made.get(on);
  };
}

export const facing=(nx,nz)=>Math.atan2(nx,-nz);

function unitAt(on,spot,{w,d,h},s,lift){
  if(on==="kerb"){
    const reach=KERB.setback*s+d/2;
    return {x:spot.x+spot.nx*reach,z:spot.z+spot.nz*reach,yaw:facing(spot.nx,spot.nz),w,d,h,base:0};
  }
  if(on==="arm"){
    const reach=ARM_OUT_M*s-w/2;
    return {x:spot.x+spot.nx*reach,z:spot.z+spot.nz*reach,yaw:Math.atan2(-spot.nz,-spot.nx),w,d,h,base:0};
  }
  if(on==="bank")return {x:spot.x+spot.nx*(d/2+.6*s),z:spot.z+spot.nz*(d/2+.6*s),yaw:facing(spot.nx,spot.nz),w,d,h,base:0};
  if(on==="wall")return {x:spot.x+spot.nx*d/2,z:spot.z+spot.nz*d/2,yaw:facing(-spot.nx,-spot.nz),w,d,h,base:lift*s};
  return {x:spot.x,z:spot.z,yaw:spot.turn,w,d,h,base:spot.base??0};
}

function judge(site,kept){
  const area=site.city,world=area.world,s=area.scale,[x0,x1,z0,z1]=area.extent,keeper=spotKeeper();
  const roads=segmentsOf(area.roads.filter(r=>!r.t).map(r=>({line:r.line,half:r.w/2})));
  const paths=segmentsOf(area.paths.map(p=>({line:p.line,half:(p.w??2*s)/2})));
  const lanes=segmentsOf(area.waterways.map(w=>({line:w.line,half:(LANE_GAP_M[w.k]??LANE_GAP_M.other)*s})));
  const built=solidIndex([...area.buildings,...area.parts]),{outlines,parts}=drawnSolids(area,area.hidden),sloped=solidIndex([...outlines,...parts].filter(f=>f.roof));
  const outside=unit=>{
    const [a,b,c,d]=boundsOf(unitRing(unit));
    return a<x0+1||b>x1-1||c<z0+1||d>z1-1||kept.some(k=>a<k[1]&&b>k[0]&&c<k[3]&&d>k[2]);
  };
  const offRoad=probes=>probes.every(([x,z])=>lineGap(roads,x,z)>=ROAD_GAP_M*s);
  const land=(unit,probes)=>heightOver(world,unitRing(unit))===0&&offRoad(probes)&&probes.every(([x,z])=>
    lineGap(paths,x,z)>=PATH_GAP_M*s&&area.waterAt(x,z)===null&&insideRings([area.outline],x,z));
  const afloat=(unit,probes,spot)=>heightOver(world,unitRing(unit))===0&&offRoad(probes)&&probes.every(([x,z])=>
    gridAt(world.water,x,z)&&lineGap(lanes,x,z)>=0)&&probes.every(([x,z])=>insideRings(spot.rings,x,z));
  const inside=(unit,spot,edge)=>probesOf({...unit,w:unit.w+2*edge,d:unit.d+2*edge}).every(([x,z])=>insideRings(spot.rings,x,z));
  const roofed=(unit,probes,spot)=>inside(unit,spot,ROOF_EDGE_M*s)&&!spot.rings.some(ring=>ring.some(([x,z])=>insideRings([unitRing(unit)],x,z)))
    &&!(spot.whole&&probes.some(([x,z])=>sloped(x,z)))
    &&Math.abs(heightOver(world,unitRing(unit))-spot.base)<1e-3;
  const clearOver=(unit,roof)=>heightOver(world,unitRing(unit))<=roof.top+1e-3;
  const seated=(unit,probes,{roof})=>probes.every(([x,z])=>roofHeight(roof,x,z)!==null)&&clearOver(unit,roof)
    &&probes.every(([x,z])=>roofHeight(roof,x,z)<=unit.base+1.4*s);
  const dormered=(unit,probes,{roof})=>{
    const c=Math.cos(unit.yaw),n=Math.sin(unit.yaw),over=(u,v)=>(roofHeight(roof,unit.x+(u*c-v*n)*s,unit.z+(u*n+v*c)*s)??-Infinity)-unit.base;
    const {front,wall,ridge,tail,side}=DORMER;
    return probes.every(([x,z])=>roofHeight(roof,x,z)!==null)&&unit.base+unit.h<=roof.top&&clearOver(unit,roof)&&over(0,-tail)>=ridge*s
      &&[-side,side].every(u=>over(u,front)>=0&&over(u,front)<.2*s&&over(u,-front)>=wall*s);
  };
  const walled=(unit,probes,spot)=>{
    if(spot.length<unit.w+.6*s||spot.top<unit.base+unit.h)return false;
    if(unit.base<HEADROOM_M*s&&probes.some(([a,b])=>lineGap(paths,a,b)<PATH_GAP_M*s))return false;
    const out=unit.d/2+2.4*s,x=unit.x+spot.nx*out,z=unit.z+spot.nz*out;
    const face=probes.map(([a,b])=>[a+spot.nx*.05*unit.d,b+spot.nz*.05*unit.d]).filter(([a,b])=>(a-unit.x)*spot.nx+(b-unit.z)*spot.nz>-unit.d*.05);
    return !face.some(([a,b])=>built(a,b))&&gridMax(world.heights,x-.1,x+.1,z-.1,z+.1)===0&&offRoad(probes)&&lineGap(roads,x+spot.nx*2*s,z+spot.nz*2*s)<WALL_REACH_M*s/2;
  };
  const footed=on=>unit=>heightOver(world,unitRing(unit))===0&&feetOf({...unit,on},s).every(foot=>land(foot,probesOf(foot)));
  const towered=(unit,_,spot)=>{
    const foot={...unit,w:TOWER.foot*s,d:TOWER.foot*s},probes=probesOf(foot);
    return heightOver(world,unitRing(unit))<TOWER.jib*s&&land(foot,probes)&&probes.every(([x,z])=>insideRings(spot.rings,x,z));
  };
  const tests={tower:towered,arm:footed("arm"),span:footed("span"),roof:roofed,slope:dormered,ridge:seated,wall:walled,bank:afloat,open:afloat};
  const fits=(on,unit,spot)=>{
    if(outside(unit)||unit.base+unit.h>world.tallest)return false;
    const probes=probesOf(unit);
    if(HELD.has(on)&&!probes.every(([x,z])=>insideRings(spot.rings,x,z)))return false;
    return keeper.free(unit.x,unit.z,Math.hypot(unit.w,unit.d)/2)&&(tests[on]??land)(unit,probes,spot);
  };
  return {fits,take:unit=>keeper.add(unit.x,unit.z,Math.hypot(unit.w,unit.d)/2)};
}

function towerSolids(unit,s){
  const parts=[{...unit,w:TOWER.foot*s,d:TOWER.foot*s}];
  for(let u=TOWER.back+TOWER.slice/2;u<TOWER.out;u+=TOWER.slice)
    parts.push({...unit,x:unit.x+u*s*Math.cos(unit.yaw),z:unit.z+u*s*Math.sin(unit.yaw),w:TOWER.slice*s,d:TOWER.depth*s,h:TOWER.top*s});
  return parts;
}

function raise(world,unit){
  const ring=unitRing(unit),{x0,z0,cell}=world.heights,top=unit.base+unit.h;
  fillRings(world.heights,[ring],top);
  const [a,b,c,d]=boundsOf(ring),low=(v,from)=>from+Math.floor((v-from)/cell)*cell,high=(v,from)=>from+Math.ceil((v-from)/cell)*cell;
  const [ax,bx,az,bz]=[low(a,x0),high(b,x0),low(c,z0),high(d,z0)];
  world.solids.push([(ax+bx)/2,(az+bz)/2,bx-ax,bz-az,top]);
}

function modelShelf(manifest){
  const entries=new Map(manifest.models.map(m=>[m.name,m])),files=name=>{const m=entries.get(name);return {near:m.file,far:m.far?.file??m.file};};
  return name=>{
    const entry=entries.get(name);
    if(!entry)return null;
    const rotor=rotorOf(entry);
    return {box:entry.box,files:files(name),rotor:rotor&&entries.has(rotor.model)?{...rotor,files:files(rotor.model)}:null};
  };
}

function propOf(model,shelf,unit){
  const {files,rotor}=shelf(model);
  return {model,files,...(rotor?{rotor}:{}),...unit};
}

function crowdedBy(placed,{x,z},gap){
  return placed.some(p=>Math.hypot(p.x-x,p.z-z)<gap);
}

function nearest(list,distanceOf,limit){
  const far=Float64Array.from(list,distanceOf),edge=far.length>limit?far.slice().sort()[limit-1]:Infinity,kept=[];
  for(let i=0;i<list.length;i++)if(far[i]<=edge)kept.push(i);
  return kept.sort((a,b)=>far[a]-far[b]).slice(0,limit).map(i=>list[i]);
}

const HELD=new Set(["plaza","park","playground","works","yard","depot"]),TOWER=Object.freeze({foot:4.6,jib:26,back:-9,out:28,top:28.9,depth:1.5,slice:1});

function placeRule({model,on,cap,gap,lift=0,under=Infinity,whole=false},{shelf,spots,court,site,order}){
  const [w,d,h]=shelf(model).box.map(v=>v*site.city.scale),s=site.city.scale,placed=[];
  const candidates=order(whole?spots(on).filter(spot=>spot.whole):spots(on),cap*TRIES);
  for(const spot of candidates){
    if(placed.length>=cap)break;
    if(spot.base>under*s)continue;
    const unit=unitAt(on,spot,{w,d,h},s,lift);
    unit.base=seatOf(on,unit,spot);
    if(crowdedBy(placed,unit,gap*s)||!court.fits(on,unit,spot))continue;
    if(on==="bank"||on==="open")unit.base=site.city.waterAt(unit.x,unit.z)??0;
    court.take(unit);
    for(const solid of on==="tower"?towerSolids(unit,s):[unit])raise(site.city.world,solid);
    placed.push(propOf(model,shelf,{...unit,on}));
  }
  return placed;
}

function parkedOn(pads,shelf,random,site){
  const s=site.city.scale,craft=PAD_CRAFT.filter(shelf);
  if(!craft.length)return [];
  const first=Math.floor(random()*craft.length);
  return pads.flatMap((pad,i)=>{
    const model=craft[(first+i)%craft.length],[w,d,h]=shelf(model).box.map(v=>v*s),deck=pad.base+.3*s;
    if(deck+h>site.city.world.tallest)return [];
    const unit={x:pad.x,z:pad.z,yaw:pad.yaw+Math.floor(random()*4)*Math.PI/2,w,d,h,base:deck};
    raise(site.city.world,unit);
    return [propOf(model,shelf,{...unit,on:"pad"})];
  });
}

function dressPlant(site,shelf,random){
  const s=site.city.scale,models=PLANT_MODELS.filter(shelf).map(model=>({model,box:shelf(model).box}));
  return site.city.world.plant.flatMap(u=>{
    const fit=models.filter(({box:[w,d,h]})=>w*s<=u.w+1e-6&&d*s<=u.d+1e-6&&h*s<=u.h+1e-6),pick=random();
    if(!fit.length)return [];
    const {model,box:[w,d,h]}=fit[Math.floor(pick*fit.length)];
    u.model=model;
    return [propOf(model,shelf,{x:u.x,z:u.z,yaw:u.yaw,w:w*s,d:d*s,h:h*s,base:u.base,on:"plant"})];
  });
}

export function placeProps(site,manifest){
  if(!site.city||site.props||!manifest?.models)return site;
  const shelf=modelShelf(manifest),rules=PROP_RULES.filter(r=>shelf(r.model));
  if(!rules.length)return site;
  const random=seeded((site.seed^0x70726f70)>>>0),[sx,sz]=site.start;
  const order=(list,limit)=>nearest(list,spot=>Math.hypot(spot.x-sx,spot.z-sz)*(NEAR_BIAS[0]+NEAR_BIAS[1]*random()),limit);
  const spots=settings(site.city,site.city.world,random),court=judge(site,keptClear(site));
  const props=dressPlant(site,shelf,random);
  for(const r of rules)props.push(...placeRule(r,{shelf,spots,court,site,order}));
  props.push(...parkedOn(props.filter(p=>p.model==="craft_helipad"),shelf,random,site));
  Object.defineProperty(site,"props",{value:props,enumerable:false});
  return site;
}
