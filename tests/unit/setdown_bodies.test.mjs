import test from "node:test";
import assert from "node:assert/strict";
import {airspace,packagesFor,createFleet} from "../../scripts/flight.js";
import {createEnergy,policy} from "../../scripts/energy.js";
import {streetGraph} from "../../scripts/city_layer.js";
import {groundShapes,groundObstacles,groundNetwork,streetLife,streetFleet,dockApron} from "../../scripts/ground.js";
import {cityBodies,groundBodies} from "../../scripts/ground_bodies.js";
import * as LW from "../../scripts/living_world.js";
import {trappedGroup,tokyo} from "./rest_groups.mjs";

const frame=1/60,low=4;

function peopleOf(site){
  const area=site.city,graph=area.streets?.()??streetGraph(area),obstacles=groundObstacles(groundShapes(area));
  const net=groundNetwork(graph,{obstacles,scale:area.scale});
  let life=null;
  const rovers=streetFleet(net,()=>life,{home:site.start,count:1,seed:site.seed});
  life=streetLife(graph,obstacles,{scale:area.scale,seed:site.seed,keep:dockApron(rovers)});
  return {life,poses:rovers.poses};
}

function setDown(site,bodies){
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=trappedGroup.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const below={x:poses[low].x,y:space.height(poses[low].x,poses[low].z)+.02,z:poses[low].z};
  const probe=createEnergy(space,poses.length,{});
  const levels=poses.map((_,i)=>i===low?probe.returnCost(below,{payload:0})+policy.reserve+1.5:90);
  const energy=createEnergy(space,poses.length,{levels});
  let looks=0;
  const options={energy,timer:()=>looks+=1e9,sliceMs:12,settleEffort:()=>({each:1,all:1}),...(bodies?{bodies}:{})};
  const fleet=createFleet(space,poses,row=>rows.push(row),()=>{},options);
  trappedGroup.forEach(({to},i)=>{if(to&&i!==low)fleet.sendTo([i],to[0],to[1],"T"+(i+1));});
  for(let k=0;k<900*60;k++){
    fleet.tick(frame);
    const row=rows.find(r=>r.event==="setDown"&&r.drone===low+1);
    if(row)return {place:{x:row.at[0],z:row.at[2]},rows};
  }
  return {place:null,rows};
}

test("a person of the people layer standing where the drone would set down sends it to other clear ground",()=>{
  const site=tokyo(2),first=setDown(site,null).place;
  assert.ok(first,"the drone sets down without people");
  const ground=peopleOf(tokyo(2)),walker=ground.life.walkers.find(w=>w.way)??ground.life.walkers[0];
  walker.way??={};
  walker.pose.x=first.x;walker.pose.z=first.z;
  const moved=setDown(tokyo(2),groundBodies(()=>[cityBodies({life:ground.life,poses:[]})])).place;
  assert.ok(moved,"the drone still sets down");
  assert.ok(Math.hypot(moved.x-first.x,moved.z-first.z)>=1.2,"it set down "+Math.hypot(moved.x-first.x,moved.z-first.z).toFixed(2)+" from the person");
});

test("a rover standing there does the same",()=>{
  const first=setDown(tokyo(2),null).place,ground=peopleOf(tokyo(2)),rover=ground.poses[0];
  rover.x=first.x;rover.z=first.z;
  const moved=setDown(tokyo(2),groundBodies(()=>[cityBodies({life:null,poses:ground.poses})])).place;
  assert.ok(moved&&Math.hypot(moved.x-first.x,moved.z-first.z)>=1.2);
});

test("people far from the drone change nothing: the same seed sets down at the same place with the same rows",()=>{
  const plain=setDown(tokyo(2),null),ground=peopleOf(tokyo(2));
  for(const p of [...ground.life.walkers.map(w=>w.pose),...ground.poses]){p.x+=1e5;p.z+=1e5;}
  const crowded=setDown(tokyo(2),groundBodies(()=>[cityBodies(ground)]));
  assert.deepEqual(crowded.place,plain.place);
  assert.deepEqual(crowded.rows.map(r=>JSON.stringify(r)),plain.rows.map(r=>JSON.stringify(r)));
});

test("the people layer and the fleet share one frame: people out and rovers stand inside the site, most on open street-level ground",()=>{
  const site=tokyo(2),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const ground=peopleOf(site),[x0,x1,z0,z1]=site.extent;
  for(let t=0;t<20;t+=1/30){ground.life.focusOn([{x:site.start[0],z:site.start[1]}]);ground.life.step(1/30);}
  const standing=groundBodies(()=>[cityBodies(ground)])();
  assert.ok(standing.length>20,standing.length+" listed");
  assert.deepEqual(standing.filter(b=>b.x<x0||b.x>x1||b.z<z0||b.z>z1),[]);
  const open=standing.filter(b=>space.height(b.x,b.z)<1).length;
  assert.ok(open>=standing.length*2/3,open+" of "+standing.length+" on open ground");
});
