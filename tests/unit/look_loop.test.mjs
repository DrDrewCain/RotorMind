import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {startModel} from "../../scripts/fleet_inference.js";
import {createMachines,statusOf} from "../../scripts/machine_model.js";
import {createFleetSense,workerFields,forWorker} from "../../scripts/fleet_sense.js";
import {SENSE_FIELDS} from "../../scripts/rover_sense.js";
import {LOOK_STALL} from "../../scripts/look_loop.js";

const ready={type:"ready",bytes:37_000_000,experts:0,expertTotal:101};
const world={features:[...workerFields],outcomes:["seconds","energy"],latent:4};
const counts=(more={})=>({sent:0,onTime:0,late:0,wrong:0,skipped:0,planner:0,restarts:0,...more});

function standIn(){
  const inbox=[];
  const worker={onmessage:null,onerror:null,postMessage(message){inbox.push(message);},terminate(){}};
  return {worker,inbox,reply:data=>worker.onmessage?.({data}),looks:()=>inbox.filter(m=>m.type==="predict")};
}

const planned="The route planner decides its orders";

function client({withWorld=world,loaded=true,timer=()=>0,stall=undefined}={}){
  const stand=standIn(),changes=[];
  const model=startModel({worker:()=>stand.worker,timer,cancel:()=>{},stall,onChange:status=>changes.push(status)});
  if(loaded)stand.reply(withWorld===null?ready:{...ready,world:withWorld});
  const machines=createMachines(()=>model.status(),{looks:id=>{const s=model.looks();return s.machines.includes(id)?s:null;}});
  return {...stand,model,changes,lines:id=>machines.of(id).status().lines.slice(1)};
}

function signalledRows(){
  const pose={x:10,z:5,yaw:.3};
  const route={points:[[10,5],[20,8],[30,8]],holds:[{s:12,node:7,span:4}]};
  const rover={id:"R1",state:"out",aboard:false,charge:80,along:0,route,dock:{bay:{x:0,z:0}},order:{payload:2,pickup:{x:30,z:8},stop:{x:40,z:20}},pace:1,pose:()=>({...pose})};
  const life={walkers:[],cars:[],crossings:new Map([[7,{signal:{},crossed:0}]]),mayCross:(node,time)=>Math.floor(time/20)%2===0};
  let clock=0;
  const senses=createFleetSense({machines:[rover],life,obstacles:{solid:()=>false,wet:()=>false},scale:1,clock:()=>clock});
  clock=1;
  return senses.tick();
}

const sensed=signalledRows();
const guarded=[{id:"R1",get row(){throw Error("the loop read the rows");}}];

test("with no trained package the loop never runs: no rows are read, nothing is sent, and no card says the model predicts",()=>{
  const c=client({withWorld:null});
  for(let second=1;second<=30;second++)c.model.look(second,guarded);
  assert.deepEqual(c.looks(),[]);
  assert.deepEqual(c.model.looks(),{state:"off",reason:"no trained package",machines:["R1"],...counts()});
  assert.deepEqual(c.lines("R1"),[planned]);
  assert.deepEqual(c.lines("D1"),[planned]);
  const loading=client({loaded:false});
  for(let second=1;second<=3;second++)loading.model.look(second,guarded);
  assert.deepEqual(loading.looks(),[]);
  assert.equal(loading.model.looks().reason,"the model is loading");
  assert.deepEqual(loading.lines("R1"),[planned],"the card already says the model is loading");
  loading.reply({...ready,world});
  loading.model.look(4,sensed);
  assert.equal(loading.looks().length,1,"a model that finishes loading starts looking at the next whole second");
});

test("a package that reads other fields than the page senses, or one that is malformed, is refused and named so, never taken for an absent one",()=>{
  const other=client({withWorld:{features:SENSE_FIELDS,outcomes:["seconds"]}});
  const broken=client({withWorld:{features:"t",outcomes:[]}});
  for(const c of [other,broken])c.model.look(1,guarded);
  assert.deepEqual([other.looks(),broken.looks()],[[],[]]);
  assert.deepEqual([other.model.looks().state,broken.model.looks().state],["refused","refused"]);
  assert.equal(other.model.looks().reason,"the trained package reads other fields than the page senses");
  assert.equal(broken.model.looks().reason,"the trained package was refused");
  assert.deepEqual(other.lines("R1"),["Predicting nothing · the trained package reads other fields than the page senses",planned]);
});

test("a look sends one row per machine with every privileged field left out, and an answer in time is taken only on the next whole fleet second and moves nothing",()=>{
  const c=client();
  assert.ok(sensed[0].row[SENSE_FIELDS.indexOf("crossing_change")]>0,"the raw row must carry a signal countdown for this test to mean anything");
  c.model.look(1,sensed);
  const [sent]=c.looks();
  assert.deepEqual(sent.rows,[forWorker(sensed[0].row)]);
  assert.equal(sent.rows[0].length,SENSE_FIELDS.length-1);
  c.reply({type:"predicted",key:sent.key,outcomes:[[40,2]]});
  assert.equal(c.model.latest(),null,"an answer waits for the whole second");
  assert.equal(c.model.looks().onTime,0);
  c.model.look(2,sensed);
  assert.deepEqual(c.model.latest(),{second:1,machines:["R1"],outcomes:[[40,2]]});
  assert.deepEqual(c.model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:2,onTime:1})});
  assert.deepEqual(c.lines("R1"),["Predicting each fleet second · 1 on time · 0 late · 0 wrong",planned]);
  assert.deepEqual(c.lines("D1"),[planned],"a machine no look covers says nothing of looks");
});

test("a slow worker's answer that misses its slot is dropped and counted once, no second look starts while the first runs, and every second without an answer is left to the planner and counted",()=>{
  const c=client();
  c.model.look(1,sensed);
  const [first]=c.looks();
  c.model.look(2,sensed);
  c.model.look(3,sensed);
  assert.equal(c.looks().length,1,"nothing more is sent while a look runs");
  assert.deepEqual(c.model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:1,late:1,skipped:2,planner:2})});
  c.reply({type:"predicted",key:first.key,outcomes:[[40,2]]});
  c.model.look(4,sensed);
  assert.equal(c.model.latest(),null,"the late answer is never taken");
  const second=c.looks()[1];
  assert.equal(second.key,first.key+1);
  c.reply({type:"predicted",key:first.key,outcomes:[[40,2]]});
  c.reply({type:"predicted",key:second.key,outcomes:[[41,2]]});
  c.model.look(5,sensed);
  assert.deepEqual(c.model.latest(),{second:4,machines:["R1"],outcomes:[[41,2]]},"the first look's late copy is never applied to the second");
  const looks=c.model.looks();
  assert.deepEqual(looks,{state:"running",reason:"",machines:["R1"],...counts({sent:3,onTime:1,late:1,wrong:1,skipped:2,planner:3})});
  assert.equal(looks.onTime+looks.planner,4,"each whole second after the first look is decided once, by the model in time or by the planner");
});

test("a silent worker has its slots counted, the loop starts again once after ten seconds without a reply, and after ten more it stops for good with the reason on the card",()=>{
  const c=client();
  for(let second=1;second<=LOOK_STALL;second++)c.model.look(second,sensed);
  assert.equal(c.looks().length,1);
  c.model.look(LOOK_STALL+1,sensed);
  assert.equal(c.looks().length,2,"the loop starts again with a fresh look");
  assert.deepEqual(c.model.looks(),{state:"running",reason:"started again after no answer from the model for 10 fleet seconds",machines:["R1"],...counts({sent:2,late:1,skipped:LOOK_STALL-1,planner:LOOK_STALL,restarts:1})});
  assert.deepEqual(c.lines("R1"),["Predicting again after a stall · 0 on time · 1 late · 0 wrong",planned]);
  for(let second=LOOK_STALL+2;second<=2*LOOK_STALL+1;second++)c.model.look(second,sensed);
  const heard=c.changes.length;
  assert.deepEqual(c.model.looks(),{state:"stopped",reason:"no answer from the model for 10 fleet seconds, after starting again once",machines:["R1"],...counts({sent:2,late:2,skipped:2*LOOK_STALL-2,planner:2*LOOK_STALL,restarts:1})});
  assert.deepEqual(c.lines("R1"),["Stopped predicting · no answer from the model for 10 fleet seconds, after starting again once",planned]);
  c.model.look(2*LOOK_STALL+2,sensed);
  assert.equal(c.looks().length,2);
  assert.ok(heard>0&&c.changes.length===heard,"the open card heard that the loop stopped, and nothing after");
});

test("the page sets the limit in fleet seconds as ten seconds of real time, so at rate 4 a quiet model is waited for 40 fleet seconds",()=>{
  const c=client({stall:LOOK_STALL*4});
  for(let second=1;second<=LOOK_STALL*4;second++)c.model.look(second,sensed);
  assert.equal(c.model.looks().restarts,0);
  c.model.look(LOOK_STALL*4+1,sensed);
  assert.equal(c.model.looks().reason,"started again after no answer from the model for 40 fleet seconds");
});

test("a wrong worker's replies are all dropped and counted: a key never sent, a wrong number of rows, a row of the wrong width, a value that is not finite, and a second reply to one look",()=>{
  const c=client();
  const send=second=>{c.model.look(second,sensed);return c.looks().at(-1);};
  let look=send(1);
  c.reply({type:"predicted",key:look.key+7,outcomes:[[1,2]]});
  c.reply({type:"predicted",key:look.key,outcomes:[[1,2],[3,4]]});
  look=send(2);
  c.reply({type:"predicted",key:look.key,outcomes:[[1,2,3]]});
  look=send(3);
  c.reply({type:"predicted",key:look.key,outcomes:[[1,Number.NaN]]});
  look=send(4);
  c.reply({type:"predicted",key:look.key,outcomes:"fast"});
  look=send(5);
  c.reply({type:"predicted",key:look.key,outcomes:[new Float32Array([1,2])]});
  c.reply({type:"predicted",key:look.key,outcomes:[[1,2]]});
  send(6);
  assert.deepEqual(c.model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:6,onTime:1,wrong:6,planner:4})});
  assert.deepEqual(c.model.latest().outcomes,[[1,2]]);
});

test("a new world forgets the old one's look: its answer is neither counted nor taken, and a late answer to a direct prediction is not a look's",async()=>{
  const timers=[];
  const c=client({timer:fn=>{timers.push(fn);return timers.length-1;}});
  c.model.look(1,sensed);
  const [old]=c.looks();
  c.model.restartLooks();
  c.reply({type:"predicted",key:old.key,outcomes:[[40,2]]});
  const direct=c.model.predict([forWorker(sensed[0].row)]);
  timers.at(-1)();
  assert.equal(await direct,null);
  c.reply({type:"predicted",key:old.key+1,outcomes:[[9,9]]});
  c.model.look(1,sensed);
  c.model.look(2,sensed);
  assert.equal(c.model.latest(),null);
  assert.deepEqual(c.model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:1,late:1,skipped:1,planner:1})});
});

test("a model worker that starts again takes its look with it: nothing is counted against the new worker, and the loop looks again once it is ready",()=>{
  const made=[],pauses=[];
  const model=startModel({worker:()=>{const stand=standIn();made.push(stand);return stand.worker;},timer:(fn,ms)=>{pauses.push({fn,ms});return pauses.length-1;},cancel:()=>{},pauses:[7]});
  made[0].reply({...ready,world});
  model.look(1,sensed);
  assert.equal(made[0].looks().length,1);
  made[0].worker.onerror();
  model.look(2,sensed);
  assert.deepEqual(model.looks(),{state:"off",reason:"the model is starting again",machines:["R1"],...counts()});
  pauses.find(({ms})=>ms===7).fn();
  made[1].reply({...ready,world});
  model.look(3,sensed);
  const [again]=made[1].looks();
  assert.equal(again.rows.length,1);
  made[1].reply({type:"predicted",key:again.key,outcomes:[[40,2]]});
  model.look(4,sensed);
  assert.deepEqual(model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:2,onTime:1})});
});

test("a worker that starts again between two whole seconds does not leave the loop waiting for the old worker's answer",()=>{
  const made=[];
  const model=startModel({worker:()=>{const stand=standIn();made.push(stand);return stand.worker;},timer:(fn,ms)=>{if(ms===0)fn();return 0;},cancel:()=>{}});
  made[0].reply({...ready,world});
  model.look(1,sensed);
  made[0].worker.onerror();
  made[1].reply({...ready,world});
  model.look(2,sensed);
  assert.equal(made[1].looks().length,1);
  assert.deepEqual(model.looks(),{state:"running",reason:"",machines:["R1"],...counts({sent:1})});
});

test("the look line stands above the lines the live learner gives a card",()=>{
  const looks={state:"running",reason:"",machines:["R1"],...counts({sent:3,onTime:2})};
  const machines=createMachines(()=>statusOf("ready"),{told:()=>({lines:id=>["told of "+id]}),looks:id=>id==="R1"?looks:null});
  assert.deepEqual(machines.of("R1").status().lines.slice(1),["Predicting each fleet second · 2 on time · 0 late · 0 wrong","told of R1"]);
  assert.deepEqual(machines.of("D1").status().lines.slice(1),["told of D1"]);
});

test("the page tells the model each whole fleet second after sensing, waits ten real seconds at its own rate, and forgets the old world's look",()=>{
  const page=readFileSync(new URL("../../scripts/world_lab.html",import.meta.url),"utf8");
  assert.match(page,/^import \{LOOK_STALL\} from "\/look_loop\.js";$/m);
  assert.ok(page.includes("fleetWorld.onSecond(second=>{const sensed=senses?.tick()??null;fleetModel?.look?.(second,sensed);});"));
  assert.ok(page.includes("stall:LOOK_STALL*flightRate"));
  const begins=page.slice(page.indexOf("function initVehicle(){"),page.indexOf("worldModule.createWorld("));
  assert.ok(begins.includes("fleetModel?.restartLooks?.()"));
});

test("the answer to a look given up as silent, when it comes at last, was already counted late and is not counted wrong as well",()=>{
  const c=client();
  for(let second=1;second<=LOOK_STALL+1;second++)c.model.look(second,sensed);
  const [silent,fresh]=c.looks();
  c.reply({type:"predicted",key:silent.key,outcomes:[[40,2]]});
  assert.deepEqual([c.model.looks().late,c.model.looks().wrong],[1,0]);
  c.reply({type:"predicted",key:fresh.key,outcomes:[[41,2]]});
  c.model.look(LOOK_STALL+2,sensed);
  assert.deepEqual(c.model.latest(),{second:LOOK_STALL+1,machines:["R1"],outcomes:[[41,2]]});
});
