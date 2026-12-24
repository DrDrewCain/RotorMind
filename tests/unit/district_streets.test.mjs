import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {citySite,insideRings,signedArea,unitRing} from "../../scripts/city_layer.js";
import {DISTRICT_MAPS,LEVELS,districtStreets,fitted,stripeQuads} from "../../scripts/district_streets.js";
import {MARKING,streetStrips} from "../../scripts/street_paint.js";
import {evenRows} from "../../scripts/city_ribbons.js";
import {prepareSite} from "../../scripts/world_setup.js";
import {readCity} from "./city_file.mjs";
import {withStreetParts} from "./street_part_library.mjs";

const manifest=withStreetParts(JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url))));
const map=DISTRICT_MAPS["4887398"],site=prepareSite(citySite(readCity(map.slug),{manifest}),manifest),area=site.city,s=area.scale;
const district={width:232,depth:222},boxes=[[20,20,14,14,9],[-60,30,8,8,5]];
const made=districtStreets(site,map,{...district,boxes}),to=fitted(area.frame,map);
const inside=([x,z],pad=0)=>Math.abs(x)<=district.width/2+pad&&Math.abs(z)<=district.depth/2+pad;
const layerOf=name=>made.surfaces.filter(l=>l.level===LEVELS[name]);
const covers=(layers,p)=>layers.some(l=>l.polygons.some(ring=>insideRings([ring],...p)));

test("the map frame puts a corner where the older map has it",()=>{
  const [x,z]=to(area.frame.fromLatLon(41.8790,-87.6368));
  assert.ok(Math.abs(x+115.9)<.2&&Math.abs(z-111.2)<.1,x+", "+z);
  assert.deepEqual(to(area.frame.fromLatLon(map.lat,map.lon)).map(v=>Math.abs(Math.round(v*1e6))),[0,0]);
});

test("the scene has the same street, driveway and bike lane surface as the page at every spot",()=>{
  const kinds={drive:"drive",road:"street",lane:"lane"},rings=Object.fromEntries(Object.keys(kinds).map(k=>[k,[]]));
  for(const {surface,rows} of streetStrips(area))rows.slice(1).forEach((row,i)=>{
    const ring=[rows[i].left,row.left,row.right,rows[i].right].map(to);
    if(ring.some(p=>inside(p,20)))rings[surface].push(ring);
  });
  let met=0;
  for(let x=-114.3;x<116;x+=3.1)for(let z=-109.7;z<111;z+=3.3)for(const [surface,level] of Object.entries(kinds)){
    const wanted=rings[surface].some(ring=>insideRings([ring],x,z));
    assert.equal(covers(layerOf(level),[x,z]),wanted,level+" at "+x+", "+z);
    met+=wanted;
  }
  assert.ok(met>500,String(met));
});

test("lane lines lie on their street and crossings carry stripes",()=>{
  for(const [lines,ground] of [["streetLine","street"],["laneLine","lane"],["stripe","crossing"]]){
    const rings=layerOf(lines).flatMap(l=>l.polygons);
    assert.ok(rings.length>100&&LEVELS[lines]>LEVELS[ground],lines);
    for(const ring of rings.filter((_,i)=>i%7===0)){
      const middle=[0,1].map(k=>ring.reduce((t,p)=>t+p[k],0)/ring.length);
      if(inside(middle))assert.ok(covers(layerOf(ground),middle),lines+" at "+middle);
    }
  }
});

test("dashes keep the length and beat that the page paints",()=>{
  const rows=evenRows([[0,0],[24*s,0]],6.6*s/2),quads=stripeQuads({rows,marking:[MARKING.oneWay,6.6],dash:{from:0,stretch:1}},s);
  assert.deepEqual(quads.map(({ring})=>[Math.min(...ring.map(p=>p[0]))/s,Math.max(...ring.map(p=>p[0]))/s].map(v=>+v.toFixed(6))),[[4.5,7.5],[16.5,19.5]]);
  for(const {ring} of quads)for(const [,z] of ring)assert.ok(Math.abs(Math.abs(z)/s-.06)<1e-9);
});

test("street parts stand at the page's place and heading, inside the scene and off its boxes",()=>{
  const spots=new Map(site.streetParts.map(p=>[to([p.x,p.z]).map(v=>v.toFixed(3)).join(),p])),wanted=[...spots.values()].filter(p=>inside(to([p.x,p.z]),-3));
  assert.ok(made.parts.length>150);
  for(const part of made.parts){
    const source=spots.get([part.x,part.z].map(v=>v.toFixed(3)).join());
    assert.equal(part.name,source.model);
    assert.deepEqual([part.turn,part.scale],[-source.yaw,s]);
    assert.equal(part.altitude,LEVELS[{symbol:"lane",cover:"street",drain:"street"}[source.kind]??"part"]);
    const ring=unitRing({...source,x:part.x,z:part.z});
    assert.ok(ring.every(p=>inside(p)&&boxes.every(([x,z,w,d])=>Math.abs(p[0]-x)>w/2||Math.abs(p[1]-z)>d/2)));
  }
  const kept=new Set(made.parts.map(p=>[p.x,p.z].map(v=>v.toFixed(3)).join()));
  for(const p of wanted){
    const [x,z]=to([p.x,p.z]);
    if(boxes.every(([bx,bz,w,d])=>Math.abs(x-bx)>w/2+2||Math.abs(z-bz)>d/2+2))assert.ok(kept.has([x,z].map(v=>v.toFixed(3)).join()),p.kind);
  }
});

test("kerbs line the streets, stop at junctions and open at dropped kerbs",()=>{
  assert.ok(made.kerb.lines.length>300);
  const streets=layerOf("street");
  let astray=0;
  for(const [ax,az,bx,bz] of made.kerb.lines){
    assert.ok(inside([ax,az])&&inside([bx,bz]));
    const x=(ax+bx)/2,z=(az+bz)/2,l=Math.hypot(bx-ax,bz-az),nx=-(bz-az)/l*.1,nz=(bx-ax)/l*.1;
    if(covers(streets,[x+nx,z+nz])===covers(streets,[x-nx,z-nz]))astray++;
  }
  assert.ok(astray<=made.kerb.lines.length/200,"at a street edge, but for "+astray);
  for(const p of site.streetParts.filter(p=>p.kind==="ramp")){
    const [x,z]=to([p.kerb.x,p.kerb.z]);
    if(!inside([x,z],-3))continue;
    for(const [ax,az,bx,bz] of made.kerb.lines){
      const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz)));
      assert.ok(Math.hypot(x-ax-t*dx,z-az-t*dz)>.25,"open at "+[x,z]);
    }
  }
});

test("surfaces come lowest first with a gap between them",()=>{
  const levels=Object.values(LEVELS);
  levels.slice(1).forEach((v,i)=>assert.ok(v-levels[i]>=.00099));
  assert.deepEqual(made.surfaces.map(l=>l.level),[...made.surfaces.map(l=>l.level)].sort((a,b)=>a-b));
});

test("no two faces of one level cover the same spot",()=>{
  const middleOf=ring=>[0,1].map(k=>ring.reduce((t,p)=>t+p[k],0)/ring.length);
  for(const name of Object.keys(LEVELS)){
    const rings=layerOf(name).flatMap(l=>l.polygons),boxed=rings.map(ring=>({ring,xs:ring.map(p=>p[0]),zs:ring.map(p=>p[1])}));
    for(const ring of rings.filter((_,i)=>i%5===0)){
      const [x,z]=middleOf(ring);
      assert.ok(Math.abs(signedArea(ring))>=1e-4);
      assert.equal(boxed.filter(b=>Math.min(...b.xs)<=x&&Math.max(...b.xs)>=x&&Math.min(...b.zs)<=z&&Math.max(...b.zs)>=z&&insideRings([b.ring],x,z)).length,1,name+" at "+x+", "+z);
    }
  }
});
