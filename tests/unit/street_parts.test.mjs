import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {citySite,gridAt,gridMax,insideRings,streetGraph,unitRing} from "../../scripts/city_layer.js";
import {placeChargers,placeDeliveryPoints} from "../../scripts/drone.js";
import {placeProps} from "../../scripts/city_props.js";
import {PART_RULES,placeStreetParts} from "../../scripts/street_parts.js";
import {drawnWidth,isBikeLane,isDriveway,isPavedStreet} from "../../scripts/city_ribbons.js";
import {streetNetwork} from "../../scripts/street_paint.js";
import {kerbOpened} from "../../scripts/city_near.js";
import {GROUND_KINDS,groundNetwork,groundObstacles,groundRoute,groundShapes,pickupDocks} from "../../scripts/ground.js";
import {prepareSite} from "../../scripts/world_setup.js";
import {readCity} from "./city_file.mjs";
import {withStreetParts,withoutStreetParts} from "./street_part_library.mjs";

const real=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const without=withoutStreetParts(real),manifest=withStreetParts(real);
const siteOf=(slug,library)=>placeProps(placeDeliveryPoints(placeChargers(citySite(readCity(slug),{manifest:library,seed:7}))),library);

const segmentGap=([ax,az],[bx,bz],[x,z])=>{
  const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz||1)));
  return Math.hypot(x-ax-t*dx,z-az-t*dz);
};
const lineGap=(line,p)=>Math.min(...line.slice(1).map((q,i)=>segmentGap(line[i],q,p)));
const drawnOver=({rows},v)=>rows.slice(1).some((row,i)=>insideRings([[rows[i].left,row.left,row.right,rows[i].right]],...v));
const alongLane=(way,{x,z,yaw})=>way.line.slice(1).some(([bx,bz],i)=>{
  const [ax,az]=way.line[i];
  return segmentGap([ax,az],[bx,bz],[x,z])<=drawnWidth(way)/2&&Math.abs(Math.sin(yaw)*(bx-ax)-Math.cos(yaw)*(bz-az))>=.85*Math.hypot(bx-ax,bz-az);
});
const cornersOf=p=>[...unitRing(p),[p.x,p.z]];

for(const slug of ["chicago-downtown","barcelona"]){
  const site=siteOf(slug,manifest),plain=siteOf(slug,without),area=site.city,s=area.scale,{shapes}=streetNetwork(area);
  const before=JSON.stringify([site.props,area.roads,area.paths]);
  placeStreetParts(site,manifest);
  placeStreetParts(plain,without);
  const parts=site.streetParts,of=kind=>parts.filter(p=>p.kind===kind);
  const boxed=[...shapes.keys()].map(way=>{const xs=way.line.map(p=>p[0]),zs=way.line.map(p=>p[1]);return {way,box:[Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)]};});
  const walks=area.paths.filter(p=>!p.t&&!isBikeLane(p)&&p.line.length>1).map(way=>{const xs=way.line.map(p=>p[0]),zs=way.line.map(p=>p[1]);return {way,box:[Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)]};});
  const around=(list,{x,z},reach=4)=>list.filter(({box:[x0,x1,z0,z1]})=>x>x0-reach&&x<x1+reach&&z>z0-reach&&z<z1+reach).map(v=>v.way);
  const edgeGap=(way,p)=>(lineGap(way.line,p)-drawnWidth(way)/2)/s;

  test(slug+": the street parts change no height, solid, prop, map line or route",()=>{
    assert.equal(plain.streetParts,undefined);
    assert.ok(parts.length>500);
    assert.deepEqual(site.city.world.heights.data,plain.city.world.heights.data);
    assert.deepEqual(site.city.world.roads.data,plain.city.world.roads.data);
    assert.deepEqual([site.city.world.solids,site.city.solids,site.boxes,site.city.world.tallest],[plain.city.world.solids,plain.city.solids,plain.boxes,plain.city.world.tallest]);
    assert.equal(JSON.stringify([site.props,area.roads,area.paths]),before);
    assert.equal(before,JSON.stringify([plain.props,plain.city.roads,plain.city.paths]));
    const planned=({city})=>{
      const net=groundNetwork(streetGraph(city),{obstacles:groundObstacles(groundShapes(city)),scale:city.scale}),edges=net.edges.map((e,edge)=>({edge,s:0,valid:e.valid})).filter(e=>e.valid[0]);
      return Array.from({length:12},(_,k)=>groundRoute(net,edges[k*37%edges.length],edges[(k*211+90)%edges.length]));
    };
    const routes=planned(site);
    assert.ok(routes.filter(Boolean).length>3);
    assert.deepEqual(routes,planned(plain));
  });

  test(slug+": no separator stands where a rover or walking robot drives or docks",()=>{
    const graph=streetGraph(area),obstacles=groundObstacles(groundShapes(area)),homes=pickupDocks(graph,{scale:s,start:site.start,pickups:site.points.filter(p=>p.role==="pickup")});
    for(const spec of [GROUND_KINDS.rover,GROUND_KINDS.walker]){
      const net=groundNetwork(graph,{obstacles,scale:s,spec}),docks=homes(net,2).map(d=>[[d.x,d.z],[d.bay.x,d.bay.z]]);
      assert.equal(docks.length,2);
      for(const p of of("separator")){
        const lines=[...net.near(p.x,p.z,4*s)].map(k=>net.edges[k]).filter(e=>e.valid.some(Boolean)).map(e=>e.points);
        for(const line of [...lines,...docks])assert.ok(cornersOf(p).every(v=>lineGap(line,v)>=spec.half*s),spec.kind+" meets a separator at "+[p.x,p.z]);
      }
    }
  });

  test(slug+": nothing stands in a building, on a lamp post, on a prop or in the water",()=>{
    for(const p of parts){
      const ring=unitRing(p),xs=ring.map(v=>v[0]),zs=ring.map(v=>v[1]);
      assert.equal(gridMax(area.world.heights,Math.min(...xs),Math.max(...xs),Math.min(...zs),Math.max(...zs)),0,p.kind);
      assert.ok(cornersOf(p).every(([x,z])=>!gridAt(area.world.water,x,z)&&insideRings([area.outline],x,z)),p.kind);
    }
  });

  test(slug+": painted bicycles lie inside a mapped bike lane, off every crossing and street",()=>{
    assert.ok(of("symbol").length>20);
    for(const p of of("symbol")){
      const ways=around(boxed,p),lanes=ways.filter(isBikeLane);
      assert.ok(lanes.some(way=>cornersOf(p).every(v=>edgeGap(way,v)<-.2)),"in a lane at "+[p.x,p.z]);
      for(const way of ways.filter(w=>!isBikeLane(w)))assert.ok(alongLane(way,p)||!drawnOver(shapes.get(way),[p.x,p.z]),"off "+way.id);
      for(const way of around(walks,p))assert.ok(edgeGap(way,[p.x,p.z])>.25,"off path "+way.id);
    }
  });

  test(slug+": separators stand between a mapped bike lane and its street, clear of driveways, crossings and junctions",()=>{
    const {clear,room}=PART_RULES.separator;
    assert.ok(of("separator").length>100);
    for(const p of of("separator")){
      const ways=around(boxed,p),gaps=ways.map(way=>({way,gap:Math.min(...cornersOf(p).map(v=>edgeGap(way,v)))}));
      assert.ok(gaps.every(({way,gap})=>gap>=(isDriveway(way)?clear:0)-.001),"on no way at "+[p.x,p.z]);
      assert.ok(gaps.some(({way,gap})=>isBikeLane(way)&&gap<.3),"beside a lane");
      assert.ok(gaps.some(({way,gap})=>!isBikeLane(way)&&!isDriveway(way)&&!isPavedStreet(way)&&gap<=room[1]+.3),"beside a street");
      const lane=gaps.filter(({way})=>isBikeLane(way)).sort((a,b)=>a.gap-b.gap)[0].way,out=[Math.sin(p.yaw),-Math.cos(p.yaw)];
      const facingStreet=gaps.some(({way})=>!isBikeLane(way)&&!isDriveway(way)&&!isPavedStreet(way)&&edgeGap(way,[p.x+out[0]*s,p.z+out[1]*s])<edgeGap(way,[p.x,p.z])&&edgeGap(way,[p.x,p.z])<=room[1]+.3);
      assert.ok(facingStreet&&edgeGap(lane,[p.x-out[0]*s,p.z-out[1]*s])<0,"between lane and street at "+[p.x,p.z]);
      for(const way of around(walks,p))assert.ok(edgeGap(way,[p.x,p.z])>.25,"off path "+way.id);
    }
  });

  test(slug+": dropped kerbs lie on mapped crossings and aprons on mapped driveways, at the edge of a street",()=>{
    const crossings=walks.filter(({way})=>way.c==="crossing"),drives=boxed.filter(({way})=>isDriveway(way));
    assert.ok(of("ramp").length>200&&of("apron").length>10);
    for(const [kind,mapped] of [["ramp",crossings],["apron",drives]])for(const p of of(kind)){
      assert.ok(around(mapped,p).some(way=>lineGap(way.line,[p.kerb.x,p.kerb.z])<1e-6),kind);
      assert.ok(around(boxed,p).some(way=>!isDriveway(way)&&!isBikeLane(way)&&Math.abs(edgeGap(way,[p.kerb.x,p.kerb.z]))<=.7),kind+" at a street edge");
      assert.ok(around(boxed,p).filter(isBikeLane).every(way=>edgeGap(way,[p.x,p.z])>0),kind+" off bike lanes");
    }
  });

  test(slug+": drains and covers are sparse and keep off crossings and junctions",()=>{
    const junctionGap=(p,own)=>around(boxed,p).filter(way=>!own.includes(way)).map(way=>edgeGap(way,[p.x,p.z]));
    for(const kind of ["drain","cover"]){
      const roads=[...shapes.keys()].filter(w=>!isBikeLane(w)&&!isDriveway(w)),metres=roads.reduce((t,w)=>t+shapes.get(w).rows.at(-1).along/s,0);
      assert.ok(of(kind).length>50&&of(kind).length<metres/25,kind);
      for(const p of of(kind))for(const way of around(walks,p).filter(w=>w.c==="crossing"))assert.ok(edgeGap(way,[p.x,p.z])>.5,kind+" off "+way.id);
    }
    for(const {kerb:{x,z,nx,nz}} of of("drain"))for(const along of [-2.9,2.9]){
      const spot=[x-nz*along*s,z+nx*along*s];
      assert.ok(around(boxed,{x,z}).every(way=>edgeGap(way,spot)>-.2),"drain on an unbroken kerb at "+[x,z]);
    }
    for(const p of of("cover")){
      const inside=around(boxed,p).filter(way=>edgeGap(way,[p.x,p.z])<0);
      assert.ok(inside.length>=1&&inside.every(way=>!isBikeLane(way)&&!isDriveway(way)),"in the carriageway");
      const own=inside.flatMap(way=>[way,...shapes.get(way).joins]);
      assert.ok(junctionGap(p,own).every(gap=>gap>.8),"off junctions");
    }
  });

  test(slug+": the kerb is open over the whole width of a part and closed beside it",()=>{
    for(const p of parts.filter(p=>p.kerb).slice(0,300)){
      const {x,z,nx,nz,half}=p.kerb,at=k=>[x-nz*k,z+nx*k],pieces=kerbOpened(at(-half-1),at(half+1),[p.kerb],s);
      assert.equal(pieces.length,2);
      assert.ok(Math.abs(pieces.reduce((t,[a,b])=>t+Math.hypot(b[0]-a[0],b[1]-a[1]),0)-2)<1e-6);
      assert.ok(pieces.flat().every(v=>Math.hypot(v[0]-x,v[1]-z)>half-1e-6));
    }
  });
}

test("a kerb far from every part, or crossing its line, is left whole",()=>{
  const gap={x:0,z:0,nx:0,nz:1,half:.5};
  assert.deepEqual(kerbOpened([-3,2],[3,2],[gap],.25),[[[-3,2],[3,2]]]);
  assert.deepEqual(kerbOpened([-3,0],[3,0],[],.25),[[[-3,0],[3,0]]]);
  assert.deepEqual(kerbOpened([-3,0],[3,0],[gap],.25),[[[-3,0],[-.5,0]],[[.5,0],[3,0]]]);
});

test("the same city gets the same parts, once, and a library without them gets none",()=>{
  const prepared=prepareSite(citySite(readCity("berlin"),{manifest,seed:7}),manifest),again=placeStreetParts(siteOf("berlin",manifest),manifest),count=prepared.streetParts.length;
  assert.deepEqual(again.streetParts,prepared.streetParts);
  assert.equal(placeStreetParts(prepared,manifest).streetParts.length,count);
  assert.equal(placeStreetParts(prepared,manifest).streetParts,prepared.streetParts);
  assert.equal(prepareSite(citySite(readCity("berlin"),{manifest:without,seed:7}),without).streetParts,undefined);
  assert.ok(!Object.keys(prepared).includes("streetParts"));
});
