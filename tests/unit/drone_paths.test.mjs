import test from "node:test";
import assert from "node:assert/strict";
import {heightGrid,searchPath,pathCost,overTheTop} from "../../scripts/drone_paths.js";

const prices={metresPerUnit:1,level:{speed:15,watts:400},up:{speed:5,watts:700},down:{speed:4,watts:380}};
const tower=(x,z)=>Math.abs(x-50)<=10&&Math.abs(z)<=10?50:0;
const wall=(x,z)=>Math.abs(x-50)<=5?50:0;
const space=height=>({height,ceiling:120,inside:(x,z)=>x>=-20&&x<=120&&Math.abs(z)<=60});

test("around a single tower the fastest path within the limits stays low, while flying over the top costs climbing and descending",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const grid=heightGrid(space(tower),{x0:-20,x1:120,z0:-60,z1:60},2);
  const fast=searchPath(grid,from,to,prices,"seconds",{levels:2,ceiling:120});
  const over=pathCost(overTheTop(from,to,52),prices);
  assert.ok(fast.path.every(p=>p.y<50),"the fastest path climbed over the tower");
  assert.ok(fast.cost.seconds<over.seconds/2,fast.cost.seconds+" against "+over.seconds);
  assert.ok(fast.cost.seconds>=100/15-1e-9);
  assert.ok(fast.expanded>0&&fast.ms>=0);
});

test("a wall across the whole map leaves only the way over, which costs what flying over the top costs",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const grid=heightGrid(space(wall),{x0:-20,x1:120,z0:-60,z1:60},2);
  const cheap=searchPath(grid,from,to,prices,"joules",{levels:2,ceiling:120});
  const over=pathCost(overTheTop(from,to,52),prices);
  assert.ok(Math.max(...cheap.path.map(p=>p.y))>=50);
  assert.ok(Math.abs(cheap.cost.joules-over.joules)/over.joules<.05,cheap.cost.joules+" against "+over.joules);
  for(const p of cheap.path)assert.ok(p.y>=grid.topAt(p.x,p.z)-1e-9);
});

test("a path is priced by climbing, cruising and descending at their own speeds and powers, in metres",()=>{
  const cost=pathCost([{x:0,y:0,z:0},{x:0,y:10,z:0},{x:30,y:10,z:0},{x:30,y:2,z:0}],{...prices,metresPerUnit:4});
  assert.ok(Math.abs(cost.seconds-(40/5+120/15+32/4))<1e-9);
  assert.ok(Math.abs(cost.joules-(700*8+400*8+380*8))<1e-9);
  assert.deepEqual([cost.climb,cost.cruise,cost.descent].map(Math.round),[40,120,32]);
});
