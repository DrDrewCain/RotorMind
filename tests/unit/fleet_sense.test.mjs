import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {createFleetSense,STAGES,stageOf,forWorker,workerFields} from "../../scripts/fleet_sense.js";
import {SENSE_FIELDS,SENSE_PRIVILEGED} from "../../scripts/rover_sense.js";

const recordedWith="203af7dee201cb7fbda3021301d87a9124ceec6fd7ed3b08f2d972725d750652";
const at=name=>SENSE_FIELDS.indexOf(name);

test("the page senses with rover_sense.js exactly as the motion-02-simulator rows were recorded with it, byte for byte",()=>{
  assert.equal(createHash("sha256").update(readFileSync(new URL("../../scripts/rover_sense.js",import.meta.url))).digest("hex"),recordedWith);
});

test("a machine's stage comes from its own state, the same numbers the recorder writes, and a trip with no pickup is carried to its drop from the start",()=>{
  const machine=(state,order,aboard)=>({id:"R1",state,order,aboard});
  const order={id:"S1"};
  assert.deepEqual([
    machine("docked",null,false),machine("out",order,false),machine("load",order,true),machine("out",order,true),machine("drop",order,true),
    machine("back",order,false),machine("out",null,false),machine("stuck",null,false)
  ].map(stageOf),[0,1,2,3,4,7,0,8]);
  assert.equal(stageOf(machine("out",{id:null},true)),STAGES.toDrop);
});

test("rows handed on for the worker leave out every privileged field and keep every other field in order",()=>{
  assert.deepEqual(SENSE_PRIVILEGED,["crossing_change"]);
  assert.deepEqual(workerFields,SENSE_FIELDS.filter(name=>name!=="crossing_change"));
  const row=SENSE_FIELDS.map((_,k)=>k+.5);
  assert.deepEqual(forWorker(row),row.filter((_,k)=>k!==at("crossing_change")));
});

function fakeMachine(id){
  return {id,state:"docked",order:null,aboard:false,charge:90,along:0,route:null,dock:{bay:{x:0,z:0}},pace:1,pose:()=>({x:0,z:0,yaw:0})};
}
const quietLife={walkers:[],cars:[],crossings:new Map(),mayCross:()=>true};
const open={solid:()=>false,wet:()=>false};

test("the loop senses once per second of fleet time under uneven frame steps, keeps the last rows for each machine without privileged fields, and counts what each pass cost",()=>{
  let clock=0,ms=0;
  const machines=[fakeMachine("R1"),fakeMachine("W1")];
  const loop=createFleetSense({machines,life:quietLife,obstacles:open,scale:.25,clock:()=>clock,keep:3,timer:()=>ms+=.25});
  const stamps=[];
  for(const dt of Array.from({length:400},(_,k)=>[1/60,1/30,.1,.05][k%4])){
    clock+=dt;
    const sensed=loop.tick();
    if(sensed)stamps.push(sensed[0].row[at("t")]);
  }
  assert.equal(stamps.length,Math.floor(clock));
  stamps.forEach((t,k)=>{assert.ok(t>=k+1&&t<k+1+.1+1e-9,"sensed at "+t);});
  assert.equal(loop.recent("R1").length,3);
  assert.ok(loop.recent("W1").every(row=>row.length===workerFields.length));
  const summary=loop.summary();
  assert.deepEqual(summary.machines,["R1","W1"]);
  assert.deepEqual(summary.cost,{passes:stamps.length,lastMs:.25,maxMs:.25,totalMs:.25*stamps.length});
  assert.equal(summary.failed,"");
});

test("a machine that cannot be sensed stops the loop with the reason and never throws into the page's frame",()=>{
  let clock=0;
  const broken={...fakeMachine("R2"),pose:()=>{throw Error("R2 has no pose");}};
  const loop=createFleetSense({machines:[fakeMachine("R1"),broken],life:quietLife,obstacles:open,scale:1,clock:()=>clock});
  clock=1;
  assert.equal(loop.tick(),null);
  clock=2;
  assert.equal(loop.tick(),null);
  assert.equal(loop.summary().failed,"R2 has no pose");
});
