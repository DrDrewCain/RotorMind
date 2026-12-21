import test from "node:test";
import assert from "node:assert/strict";
import {createSensor,SENSE_FIELDS,SENSE_NEIGHBOURS,SENSE_RADIUS_M} from "../../scripts/rover_sense.js";

const at=name=>SENSE_FIELDS.indexOf(name);
const MILLIMETRE=.001;
const ROUNDING_ERROR_M=Math.hypot(MILLIMETRE/2,MILLIMETRE/2);
const stages={toPickup:1,toDrop:2,atDrop:3};
const rover={state:"idle",charge:1,pose:()=>({x:0,z:0,yaw:0})};
const open={solid:()=>false,wet:()=>false};

const senseWith=walkers=>createSensor({
  fleet:{vehicles:[rover]},
  life:{walkers:walkers.map(([x,z])=>({way:true,pose:{x,z,yaw:0}})),cars:[],crossings:new Map()},
  obstacles:open,
  scale:1,
  stages
}).sense(rover,0,0);

const reported=row=>Array.from({length:SENSE_NEIGHBOURS},(_,k)=>({kind:row[at("n"+k+"_kind")],f:row[at("n"+k+"_f")],s:row[at("n"+k+"_s")]}))
  .filter(slot=>slot.kind);

test("a person accepted at 19.99969 m is reported at the millimetre, which lies beyond the radius by less than the rounding error",()=>{
  const [person]=reported(senseWith([[1.2672891301582916,19.9595031017499]]));
  assert.deepEqual([person.f,person.s],[1.267,19.96]);
  const distance=Math.hypot(person.f,person.s);
  assert.ok(distance>SENSE_RADIUS_M);
  assert.ok(distance<=SENSE_RADIUS_M+ROUNDING_ERROR_M);
});

test("a person truly beyond the radius is not reported",()=>{
  assert.deepEqual(reported(senseWith([[0,20.002]])),[]);
});
