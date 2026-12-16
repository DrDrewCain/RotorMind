import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {cityArea,streetGraph} from "../../scripts/city_layer.js";
import {cityLife} from "../../scripts/city_life.js";
import {roverWorld,recordRovers} from "../../scripts/trip_record.js";
import {luckFreeChoice,luckFreeGaps,bootstrapShare,pooledLuck} from "../../scripts/hindsight_machine.js";
import {manifest,roverSource,chicago,chicagoPlace} from "./trip_fixtures.mjs";

const loop=cityArea(chicago,0);
const graph=streetGraph(loop);
const home={x:-150,z:40};

function lived(seed,before,after,reseed=null){
  const life=cityLife(graph,{scale:loop.scale,seed});
  life.focusOn([home]);
  for(let t=0;t<before;t+=1/30)life.step(1/30);
  const then=JSON.stringify(life.walkers.map(w=>w.pose));
  if(reseed!==null)life.reseed(reseed);
  for(let t=0;t<after;t+=1/30)life.step(1/30);
  return {then,now:JSON.stringify(life.walkers.map(w=>w.pose))};
}

test("street life drawn again from a new seed keeps its past, repeats for the same new seed and parts for another",()=>{
  const a=lived(3,12,30,"luck:1"),b=lived(3,12,30,"luck:1"),c=lived(3,12,30,"luck:2"),plain=lived(3,12,30);
  assert.equal(a.then,plain.then);
  assert.equal(a.now,b.now);
  assert.notEqual(a.now,c.now);
  assert.notEqual(a.now,plain.now);
});

const run=(options,world={})=>recordRovers(roverWorld({layer:chicago,manifest,seed:3,rovers:3,source:roverSource,...world}),{seed:3,seconds:1500,place:chicagoPlace,drain:900,...options});
const base=run({});
const target=base.decisions.find((d,k)=>k>=2&&d.outcome);
const before=rows=>JSON.stringify(rows.slice(0,base.decisions.indexOf(target)+1).map(d=>({...d,outcome:null,status:null,route:null})));

test("a run can draw its street life again at the moment one order is given, leaving every decision up to it as it was",()=>{
  assert.ok(target,"no delivered order after the first two");
  const one=run({reseedAt:{id:target.id,seed:"luck:1"}}),again=run({reseedAt:{id:target.id,seed:"luck:1"}}),two=run({reseedAt:{id:target.id,seed:"luck:2"}});
  assert.equal(before(one.decisions),before(base.decisions));
  assert.equal(before(two.decisions),before(base.decisions));
  assert.equal(JSON.stringify(one.decisions),JSON.stringify(again.decisions));
  assert.notEqual(JSON.stringify(one.tracks),JSON.stringify(two.tracks));
});

test("the page's dock layout puts each rover's dock beside a pickup instead of all of them beside the start",()=>{
  const near=(world,points)=>world.fleet.docks.map(d=>Math.min(...points.map(p=>Math.hypot(d.bay.x-p.x,d.bay.z-p.z)))/world.net.scale);
  const page=roverWorld({layer:chicago,manifest,seed:3,rovers:3,source:roverSource,docks:"pickup"});
  const start=roverWorld({layer:chicago,manifest,seed:3,rovers:3,source:roverSource});
  const pickups=page.site.points.filter(p=>p.role==="pickup");
  const startPoint=[{x:page.site.start[0],z:page.site.start[1]}];
  assert.ok(page.fleet.docks.length>=2,"docks "+page.fleet.docks.length);
  assert.ok(Math.max(...near(page,pickups))<Math.min(...near(start,pickups)),"page "+near(page,pickups)+" start "+near(start,pickups));
  assert.ok(Math.max(...near(start,startPoint))<Math.max(...near(page,startPoint)));
});

const r=(seconds,energy=1,late=0)=>({seconds,energy,late});
const trials=table=>Object.entries(table).flatMap(([choice,bySeed])=>Object.entries(bySeed).map(([seed,result])=>({choice,seed,result})));

test("the luck-free choice is the best mean over the picking seeds only, and a choice that ever fails there is never picked",()=>{
  const decision={id:"S1",taken:"R1",trials:trials({R1:{p1:r(100),p2:r(100),s1:r(1)},R2:{p1:r(60),p2:r(130),s1:r(1)},R3:{p1:r(10),p2:null}})};
  assert.equal(luckFreeChoice(decision,["p1","p2"]),"R2");
  const tie={id:"S2",taken:"R2",trials:trials({R1:{p1:r(90)},R2:{p1:r(90)}})};
  assert.equal(luckFreeChoice(tie,["p1"]),"R2");
});

test("the luck-free gap scores the picked choice against the planner's on unseen seeds, and can come out negative",()=>{
  const lucky={id:"S1",taken:"R1",trials:trials({R1:{p1:r(100),s1:r(100),s2:r(100)},R2:{p1:r(80),s1:r(110),s2:r(120)}})};
  const real={id:"S2",taken:"R1",trials:trials({R1:{p1:r(100),s1:r(100),s2:r(100)},R2:{p1:r(90),s1:r(90),s2:r(90)}})};
  const one=luckFreeGaps([lucky],{pick:["p1"],score:["s1","s2"]});
  assert.equal(one.orders,1);
  assert.ok(Math.abs(one.seconds-(-0.15))<1e-12,"luck-free "+one.seconds);
  assert.equal(one.hindsight.seconds,0);
  const both=luckFreeGaps([lucky,real],{pick:["p1"],score:["s1","s2"]});
  assert.ok(Math.abs(both.seconds-(-30+20)/400)<1e-12,"both "+both.seconds);
  assert.equal(both.picked,2);
  assert.ok(both.hindsight.seconds>=both.seconds);
});

test("the interval for a share resamples whole orders, repeats for the same seed and brackets the share",()=>{
  const orders=Array.from({length:40},(_,k)=>({base:{seconds:100,energy:1,late:0},chosen:{seconds:k%4===0?80:100,energy:1,late:0}}));
  const [lo,hi]=bootstrapShare(orders,"seconds",{draws:500,seed:7});
  assert.deepEqual(bootstrapShare(orders,"seconds",{draws:500,seed:7}),[lo,hi]);
  assert.ok(lo<0.05&&0.05<hi&&lo>0&&hi<0.1,"interval "+lo+" "+hi);
  const flat=orders.map(o=>({...o,chosen:o.base}));
  assert.deepEqual(bootstrapShare(flat,"seconds",{draws:200,seed:1}),[0,0]);
});

test("episodes pool into one luck-free gap over all their orders, with intervals for the picked choice and for hindsight",()=>{
  const seeds={pick:["p1"],score:["s1","s2"]};
  const a={seeds,base:{seconds:1},decisions:[{id:"S1",taken:"R1",trials:trials({R1:{p1:r(100),s1:r(100),s2:r(100)},R2:{p1:r(90),s1:r(90),s2:r(90)}})}]};
  const b={seeds,base:{seconds:1},decisions:[{id:"S1",taken:"R1",trials:trials({R1:{p1:r(100),s1:r(100),s2:r(100)},R2:{p1:r(80),s1:r(110),s2:r(120)}})}]};
  const pooled=pooledLuck([a,b],{draws:200,seed:3});
  assert.equal(pooled.episodes,2);
  assert.equal(pooled.orders,2);
  assert.ok(Math.abs(pooled.seconds-(-0.025))<1e-12);
  assert.equal(pooled.intervals.seconds.length,2);
  assert.equal(pooled.intervals.hindsight.seconds.length,2);
  assert.equal(pooled.perOrder,undefined);
});
