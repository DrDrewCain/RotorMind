import test from "node:test";
import assert from "node:assert/strict";
import {flownCost} from "../../scripts/drone_paths.js";
import {windCost} from "../../scripts/drone_wind.js";

const power=({x,y,z})=>400+2*(x*x+z*z)+30*Math.max(0,y)+5*y*y;
const craft={power,cruise:15,climb:5,descent:4,topSpeed:23,speedUp:4,braking:5,metresPerUnit:1,step:.25};
const prices={metresPerUnit:1,level:{speed:15,watts:power({x:15,y:0,z:0})},up:{speed:5,watts:power({x:0,y:5,z:0})},down:{speed:4,watts:power({x:0,y:-4,z:0})},speedUp:4,braking:5};
const path=[{x:0,y:0,z:0},{x:0,y:50,z:0},{x:600,y:50,z:0},{x:600,y:50,z:300},{x:600,y:0,z:300}];
const steady=w=>()=>w;

test("in still air a path costs what flying it costs without wind",()=>{
  const still=windCost(path,{...craft,windAt:steady({x:0,y:0,z:0})}),flown=flownCost(path,prices,prices);
  assert.ok(Math.abs(still.seconds-flown.seconds)<1e-6,still.seconds+" against "+flown.seconds);
  assert.ok(Math.abs(still.wh-flown.wh)<1e-6,still.wh+" against "+flown.wh);
});

test("a headwind costs more energy than the same wind from behind, and below the reserve of airspeed it costs no time",()=>{
  const ahead=windCost(path,{...craft,windAt:steady({x:-6,y:0,z:0})}),behind=windCost(path,{...craft,windAt:steady({x:6,y:0,z:0})});
  assert.ok(ahead.wh>behind.wh);
  assert.ok(Math.abs(ahead.seconds-behind.seconds)<1e-6);
});

test("a headwind stronger than the spare airspeed slows the drone over the ground",()=>{
  const level=[{x:0,y:10,z:0},{x:1000,y:10,z:0}];
  const calm=windCost(level,{...craft,windAt:steady({x:0,y:0,z:0})}),strong=windCost(level,{...craft,windAt:steady({x:-12,y:0,z:0})});
  assert.ok(Math.abs(strong.seconds-calm.seconds-(1000/11-1000/15))<.05,strong.seconds-calm.seconds);
  assert.equal(windCost(level,{...craft,windAt:steady({x:-24,y:0,z:0})}).seconds,Infinity);
});

test("the wind is read where the drone is and when it is there",()=>{
  const level=[{x:0,y:10,z:0},{x:300,y:10,z:0}],seen=[];
  windCost(level,{...craft,windAt:(x,y,z,t)=>{seen.push([x,t]);return {x:0,y:0,z:0};},start:100});
  assert.ok(seen[0][1]>=100&&seen.at(-1)[1]>seen[0][1]);
  assert.ok(seen.some(([x])=>x>250)&&seen.some(([x])=>x<50));
});
