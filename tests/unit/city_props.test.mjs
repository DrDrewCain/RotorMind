import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {citySite,gridMax,insideRings,unitRing} from "../../scripts/city_layer.js";
import {placeChargers,placeDeliveryPoints} from "../../scripts/drone.js";
import {PAD_CRAFT,PLANT_MODELS,PROP_RULES,feetOf,placeProps} from "../../scripts/city_props.js";
import {STREET_MODELS} from "../../scripts/ground.js";
import {STREET_PARTS} from "../../scripts/street_parts.js";
import {prepareSite} from "../../scripts/world_setup.js";
import {airspace} from "../../scripts/flight.js";
import {roofHeight} from "../../scripts/city_roofs.js";
import {readCity} from "./city_file.mjs";

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const layer=readCity("berlin");
const bare=placeDeliveryPoints(placeChargers(citySite(layer,{manifest,seed:7})));
const dressed=prepareSite(citySite(layer,{manifest,seed:7}),manifest);
const standing=dressed.props.filter(p=>p.on!=="plant");
const gapTo=([x,z,w,d],p)=>Math.hypot(Math.max(0,Math.abs(p.x-x)-w/2),Math.max(0,Math.abs(p.z-z)-d/2));

function lineGap(line,x,z){
  let least=Infinity;
  for(let i=1;i<line.length;i++){
    const [ax,az]=line[i-1],[bx,bz]=line[i],dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz||1)));
    least=Math.min(least,Math.hypot(x-ax-t*dx,z-az-t*dz));
  }
  return least;
}

test("props move no start, crate, survey zone, charger, delivery point or ceiling",()=>{
  for(const key of ["start","boxes","tags","models","zones","chargers","points","ceiling","goals","stations"])assert.deepEqual(dressed[key],bare[key],key);
  assert.equal(dressed.city.world.tallest,bare.city.world.tallest);
});

test("the same seed places the same props and another seed does not",()=>{
  const again=prepareSite(citySite(layer,{manifest,seed:7}),manifest),other=prepareSite(citySite(layer,{manifest,seed:8}),manifest);
  assert.deepEqual(again.props,dressed.props);
  assert.notDeepEqual(other.props,dressed.props);
});

test("placing twice changes nothing",()=>{
  const count=dressed.props.length,solids=dressed.city.solids.length;
  placeProps(dressed,manifest);
  assert.deepEqual([dressed.props.length,dressed.city.solids.length],[count,solids]);
});

test("a site without a model library is left alone",()=>{
  const site=citySite(layer,{manifest:null,seed:7});
  assert.equal(prepareSite(site,null).props,undefined);
  assert.equal(prepareSite(citySite(layer,{manifest:null,seed:7})).props,undefined);
});

test("props keep clear of the start, chargers, delivery points and survey zones",()=>{
  assert.ok(standing.length>50,String(standing.length));
  for(const p of standing){
    const reach=Math.hypot(p.w,p.d)/2;
    assert.ok(Math.hypot(p.x-dressed.start[0],p.z-dressed.start[1])>reach+8,p.model+" by the start");
    for(const c of dressed.chargers)for(const bay of c.bays)assert.ok(Math.hypot(bay.x-p.x,bay.z-p.z)>3.5,p.model+" by a charger");
    for(const point of dressed.points)assert.ok(gapTo(dressed.boxes[point.box],p)>3.5,p.model+" by a delivery point");
    for(const {rect:[x0,x1,z0,z1]} of dressed.zones)assert.ok(p.x<x0||p.x>x1||p.z<z0||p.z>z1,p.model+" in a survey zone");
  }
});

test("every prop is part of the height map and of the flight solids",()=>{
  const space=airspace(dressed,[]);
  for(const p of dressed.props){
    const top=p.base+p.h;
    assert.ok(gridMax(dressed.city.world.heights,p.x,p.x,p.z,p.z)>=top-1e-3,p.model+" is missing from the heights");
    assert.ok(space.height(p.x,p.z)>=top,p.model);
    assert.ok(space.boxes.some(([x,z,w,d,h])=>Math.abs(p.x-x)<=w/2&&Math.abs(p.z-z)<=d/2&&h>=top-1e-3),p.model+" is missing from the solids");
    assert.ok(top<=dressed.city.world.tallest+1e-6,p.model+" is above the ceiling");
  }
});

test("ground props stand off roads, paths and water",()=>{
  const {roads,paths,scale}=dressed.city;
  const ground=standing.filter(q=>!["roof","pad","wall","slope","ridge","bank","open","tower"].includes(q.on)).flatMap(q=>["arm","span"].includes(q.on)?feetOf(q,scale).map(f=>({...f,model:q.model})):[q]);
  assert.ok(ground.some(p=>p.on==="arm")&&ground.some(p=>p.on==="span"));
  for(const p of ground)for(const [x,z] of [...unitRing(p),[p.x,p.z]]){
    for(const r of roads)if(!r.t)assert.ok(lineGap(r.line,x,z)>r.w/2,p.model+" on "+(r.n??r.id));
    for(const way of paths)assert.ok(lineGap(way.line,x,z)>(way.w??2*scale)/2,p.model+" on a path");
    assert.equal(dressed.city.waterAt(x,z),null,p.model+" in the water");
  }
});

test("floating props stay in the water",()=>{
  const afloat=standing.filter(q=>["bank","open"].includes(q.on));
  assert.ok(new Set(afloat.map(p=>p.model)).size>=6);
  for(const p of afloat)for(const [x,z] of unitRing(p))
    assert.ok(dressed.city.water.some(w=>insideRings(w.rings,x,z)),p.model+" is ashore");
});

test("a tower crane is solid along its mast and jib and nowhere else",()=>{
  const {scale:s,solids}=dressed.city,cranes=standing.filter(p=>p.model==="works_tower_crane");
  assert.ok(cranes.length>0);
  for(const {x,z,yaw} of cranes){
    const topAt=(along,aside)=>{
      const px=x+(along*Math.cos(yaw)-aside*Math.sin(yaw))*s,pz=z+(along*Math.sin(yaw)+aside*Math.cos(yaw))*s;
      return Math.max(0,...solids.filter(([a,b,w,d])=>Math.abs(px-a)<=w/2&&Math.abs(pz-b)<=d/2).map(b=>b[4]))/s;
    };
    assert.ok(topAt(0,0)>=33);
    for(const along of [-8.5,8,18,27])assert.ok(topAt(along,0)>=28,"open air on the jib at "+along);
    for(const [along,aside] of [[15,9],[15,-9],[-20,0],[-26,0]])assert.ok(topAt(along,aside)<28,"solid air at "+along+", "+aside);
  }
});

test("every new model stands in the city, drives its streets or is named as gallery only",()=>{
  const used=new Set([...PROP_RULES.map(r=>r.model),...PAD_CRAFT,...PLANT_MODELS,...STREET_MODELS,...Object.values(STREET_PARTS)]);
  const made=manifest.models.filter(m=>["craft","traffic","street","rooftop","leisure","works"].includes(m.family)).map(m=>m.name).filter(n=>!n.startsWith("craft_rotor_"));
  assert.ok(made.length>=100,String(made.length));
  assert.deepEqual(made.filter(n=>!used.has(n)).sort(),["craft_airship","leisure_footbridge"]);
});

test("each rule keeps to its cap and spacing",()=>{
  const s=dressed.city.scale;
  for(const r of PROP_RULES){
    const own=standing.filter(p=>p.model===r.model&&p.on===r.on);
    assert.ok(own.length<=r.cap,r.model);
    own.forEach((a,i)=>own.slice(i+1).forEach(b=>assert.ok(Math.hypot(a.x-b.x,a.z-b.z)>=r.gap*s-1e-6,r.model)));
  }
});

test("aircraft wait on helipads with their rotors",()=>{
  const pads=standing.filter(p=>p.model==="craft_helipad"),craft=standing.filter(p=>p.on==="pad");
  assert.ok(pads.length>=PAD_CRAFT.length&&craft.length>0);
  for(const c of craft){
    assert.ok(pads.some(p=>p.x===c.x&&p.z===c.z&&c.base>p.base));
    assert.ok(c.rotor.hubs.length>0,c.model);
  }
});

test("a city of mostly pitched roofs still finds flat ones for its helipads",()=>{
  const paris=prepareSite(citySite(readCity("paris"),{manifest,seed:7}),manifest);
  assert.ok(paris.props.filter(p=>p.model==="craft_helipad").length>=12);
});

test("roof plant is drawn by models that fit the block they replace",()=>{
  const plant=dressed.city.world.plant,own=dressed.props.filter(p=>p.on==="plant");
  assert.equal(plant.length,bare.city.world.plant.length);
  assert.ok(own.length>0&&own.length===plant.filter(u=>u.model).length);
  own.forEach((p,i)=>{
    const u=plant.filter(q=>q.model)[i];
    assert.ok(p.x===u.x&&p.z===u.z&&p.w<=u.w+1e-6&&p.d<=u.d+1e-6&&p.h<=u.h+1e-6,p.model);
  });
});

test("wall parts back onto a wall and roof parts stand on a roof",()=>{
  const {buildings,parts}=dressed.city,solids=[...buildings,...parts];
  for(const p of standing.filter(q=>q.on==="wall")){
    const nx=-Math.sin(p.yaw),nz=Math.cos(p.yaw),reach=p.d/2+.03;
    assert.ok(solids.some(f=>insideRings(f.rings,p.x-nx*reach,p.z-nz*reach)),p.model+" hangs in the air");
    assert.ok(!solids.some(f=>insideRings(f.rings,p.x+nx*p.d*.45,p.z+nz*p.d*.45)),p.model+" faces into a building");
  }
  for(const p of standing.filter(q=>q.on==="roof"))for(const [x,z] of unitRing(p))
    assert.ok(solids.some(f=>Math.abs(f.h-p.base)<1e-6&&insideRings(f.rings,x,z)),p.model+" overhangs its roof");
});

test("pitched roofs carry only dormers and chimneys, and flat roof props keep to flat tops",()=>{
  const {buildings,parts,scale:s,world}=dressed.city,solids=[...buildings,...parts];
  const under=(x,z)=>solids.filter(f=>insideRings(f.rings,x,z)),flatTop=(f,x,z)=>!f.roof||Boolean(f.roof.deck)&&insideRings(f.roof.deck,x,z);
  for(const p of [...standing.filter(q=>q.on==="roof"),...world.plant])for(const [x,z] of unitRing(p))
    assert.ok(under(x,z).some(f=>Math.abs(f.h-p.base)<1e-6&&flatTop(f,x,z)),(p.model??"plant")+" stands on a slope");
  for(const p of standing.filter(q=>q.model==="craft_helipad"))assert.ok(under(p.x,p.z).every(f=>!f.roof||f.h<p.base-1e-6),"a helipad on a pitched building");
  const dormers=standing.filter(p=>p.model==="rooftop_dormer"),chimneys=standing.filter(p=>p.on==="ridge");
  assert.ok(dormers.length>=10&&chimneys.length>=10,dormers.length+" dormers, "+chimneys.length+" chimneys");
  for(const p of [...dormers,...chimneys])for(const [x,z] of unitRing(p)){
    const f=under(x,z).find(g=>g.roof&&p.base<g.h);
    assert.ok(f,p.model+" is off its roof");
    assert.ok(p.on==="ridge"?roofHeight(f.roof,x,z)>=p.base:p.base+p.h<=f.h+1e-6,p.model+" floats or tops the ridge");
  }
  for(const p of dormers){
    const nx=-Math.sin(p.yaw),nz=Math.cos(p.yaw),f=under(p.x,p.z).find(g=>g.roof);
    assert.equal(f.roof.cover,0,"a clay-capped dormer on a slate or metal roof");
    const front=roofHeight(f.roof,p.x+nx*1.05*s,p.z+nz*1.05*s),back=roofHeight(f.roof,p.x-nx*2*s,p.z-nz*2*s);
    assert.ok(front>=p.base&&front<p.base+.2*s,"a dormer's window wall leaves the slope");
    assert.ok(back>=p.base+1.8*s,"a dormer's ridge does not reach the slope behind it");
  }
});

test("the start, crates, charger bays and delivery points stand on open ground, never on a roof",()=>{
  const {buildings,parts}=dressed.city,solids=[...buildings,...parts];
  const spots=[[dressed.start[0],dressed.start[1]],...dressed.boxes.map(([x,z])=>[x,z]),...dressed.chargers.flatMap(c=>c.bays.map(b=>[b.x,b.z])),...dressed.points.map(p=>[p.set?.x??p.x,p.set?.z??p.z])];
  assert.ok(spots.length>20);
  for(const [x,z] of spots)assert.ok(!solids.some(f=>insideRings(f.rings,x,z)),"on a building at "+x+","+z);
});
