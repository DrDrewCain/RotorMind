import test from "node:test";
import assert from "node:assert/strict";
import {direction,flightModel,flightMonitor,FLIGHT_BYTES,loadFlight} from "../../scripts/flight_forecast.js";
import {auditFleet} from "../../scripts/flight_trials.mjs";

test("world axes, signs, dead band and ties are unambiguous",()=>{
  const vectors=[[0,.249,0],[.25,0,0],[-1,1,0],[0,1,.8],[0,-2,0],[0,0,3],[0,0,-1]];
  assert.deepEqual(vectors.map(direction),[0,1,2,3,4,5,6]);
});

test("corrupt flight weights fail closed",async()=>{
  assert.throws(()=>flightModel(new ArrayBuffer(FLIGHT_BYTES-4)),/size/);
  const w=new Float32Array(FLIGHT_BYTES/4);
  w[0]=NaN;
  assert.throws(()=>flightModel(w.buffer),/Non-finite/);
  await assert.rejects(loadFlight("invalid"),/digest/);
});

test("one-second live scores exclude pauses, dropped samples and old worlds",()=>{
  const monitor=flightMonitor(()=>({action:1,displacement:[1,0,0]}));
  const fleet={clock:0,stopped:false,space:{site:{city:{scale:.25}}},poses:[{x:0,y:1,z:0}],
    velocities:[{x:.25,y:0,z:0}],charge:()=>70,targets:[],errands:[],scanning:false,watchSeconds:0};
  function step(t){fleet.clock=t;fleet.poses[0].x=t*.25;return monitor(fleet);}
  assert.match(step(0),/Gathering/);
  assert.equal(step(1),undefined);
  assert.equal(step(2),undefined);
  assert.match(step(3),/Within 1 m\s+100.0% \(1\)/);
  assert.match(step(5),/Gathering/);
  fleet.stopped=true;
  assert.equal(step(6),"Paused");
  fleet.stopped=false;
  step(7);step(8);
  fleet.velocities[0].x=0;
  assert.match(step(9),/Changes\s+0.0% \(1\)/);
  assert.match(monitor({...fleet}),/Gathering/);
});

test("audit counts near misses even if a later tick is safe",()=>{
  const poses=[{x:0,y:1,z:0},{x:1,y:1,z:0}];
  const audit=auditFleet({poses,space:{site:{},safe:(_,y)=>y>=1},energy:{charge:()=>50}});
  audit.tick({});
  poses[1].x=10;
  poses[1].y=0;
  audit.tick({});
  assert.equal(audit.result.separationTicks,1);
  assert.equal(audit.result.unsafeTicks,1);
  assert.throws(()=>audit.event({event:"delivered",drone:1},1),/Unmatched/);
});
