import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import * as T from "../../data/robots-10/three.module.min.js";
import {cityArea,streetGraph,drawnSolids,railPillars} from "../../scripts/city_layer.js";
import {groundObstacles,groundNetwork,streetLife,streetFleet,dockApron} from "../../scripts/ground.js";
import {expedition} from "../../scripts/flight.js";
import {rng} from "../../scripts/living_world.js";
import {placeIndex} from "../../scripts/places.js";
import {fieldMotion} from "../../scripts/field_detail.js";
import {cityBodies,groundBodies} from "../../scripts/ground_bodies.js";

const CHICAGO=new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url);
const asset=path=>JSON.parse(readFileSync(new URL("../../assets/"+path,import.meta.url)));
const manifest=asset("models/manifest.json"),places=placeIndex(asset("places.json"));

function chicago(seed){
  const loop=cityArea(JSON.parse(gunzipSync(readFileSync(CHICAGO))),0),graph=streetGraph(loop),scale=loop.scale;
  const {outlines,parts}=drawnSolids(loop);
  const obstacles=groundObstacles({buildings:[...outlines,...parts].map(b=>b.rings),water:loop.water.map(w=>w.rings),posts:railPillars(loop)});
  const net=groundNetwork(graph,{obstacles,scale});
  let life=null;
  const fleet=streetFleet(net,()=>life,{home:[0,0],count:1,seed});
  life=streetLife(graph,obstacles,{scale,seed,keep:dockApron(fleet)});
  for(let t=0;t<20;t+=1/30){life.focusOn([{x:0,z:0}]);life.step(1/30);fleet.step(1/30);}
  return {life,poses:fleet.poses,scale};
}

function generated(kind,name){
  const {seed,profile}=places(name);
  const site=expedition(kind,seed,"small",rng(seed),manifest,profile);
  return {site,motion:fieldMotion(T,new T.Group(),site,new Map(),rng(seed+1),rng(seed+2))};
}

const listed=(motion,x=Number.NaN,z=Number.NaN,reach=Infinity)=>{
  const out=[];
  motion.bodies(x,z,reach,out);
  return out;
};

test("in a mapped city the people out on the street and the ground machines are listed near a point",()=>{
  const ground=chicago(3),near=groundBodies(()=>[cityBodies(ground)]);
  const out=ground.life.walkers.filter(w=>w.way),walker=out[0],rover=ground.poses[0];
  assert.ok(walker,"a walker is out");
  assert.ok(near(walker.pose.x,walker.pose.z,.05*ground.scale).some(b=>b.x===walker.pose.x&&b.z===walker.pose.z));
  assert.ok(near(rover.x,rover.z,.05*ground.scale).some(b=>b.x===rover.x&&b.z===rover.z));
  assert.equal(near(1e6,1e6,10).length,0);
  assert.equal(near().length,out.length+ground.poses.length);
});

test("nothing is asked until someone asks, and a place without people gives an empty list",()=>{
  let asked=0;
  const near=groundBodies(()=>{asked++;return [];});
  assert.equal(asked,0);
  assert.deepEqual(near(0,0,5),[]);
  assert.equal(asked,1);
  assert.deepEqual(groundBodies(()=>[null,undefined])(0,0,5),[]);
});

test("a generated town lists its pedestrians and cars as they move, and the camp lists nobody",()=>{
  const {site,motion}=generated("city","Sioux Falls");
  assert.ok(site.district);
  const before=listed(motion),[x0,x1,z0,z1]=site.extent;
  assert.ok(before.length>0);
  assert.ok(before.every(b=>b.x>=x0-1&&b.x<=x1+1&&b.z>=z0-1&&b.z<=z1+1));
  assert.ok(listed(motion,before[0].x,before[0].z,1e-6).some(b=>b.x===before[0].x&&b.z===before[0].z));
  motion.tick(5);
  assert.notDeepEqual(listed(motion),before);
  assert.deepEqual(listed(generated("camp","Rapid City").motion,0,0),[]);
});
