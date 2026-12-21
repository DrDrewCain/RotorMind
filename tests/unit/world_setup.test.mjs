import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync,existsSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {createWorld,prepareSite,stepsFor,countingTimer,STEPS_PER_SECOND,LOOK_STEPS,PLANNER} from "../../scripts/world_setup.js";
import {watchWorld,recordWorld,isWorldRecord,citySiteFor,RECORD_VERSION,TABLES} from "../../scripts/world_record.js";
import {createDrone} from "../../scripts/drone.js";
import {expedition} from "../../scripts/flight.js";
import {GROUND_MODELS} from "../../scripts/ground.js";
import {cityRequest} from "../../scripts/city_layer.js";
import {placeIndex} from "../../scripts/places.js";
import {SENSE_FIELDS} from "../../scripts/rover_sense.js";
import {senseGround,workerFields} from "../../scripts/fleet_sense.js";
import {startModel} from "../../scripts/fleet_inference.js";
import * as LW from "../../scripts/living_world.js";

const json=path=>JSON.parse(readFileSync(new URL("../../"+path,import.meta.url)));
const manifest=json("assets/models/manifest.json");
// Allow full-length city deliveries to finish before comparing the three playback rates.
const seconds=300,start=Date.UTC(2026,11,16,15);
const at=name=>SENSE_FIELDS.indexOf(name);
const reading=(windSpeed,toward,temperature)=>({condition:"cloud",intensity:.4,wind:[toward[0]*windSpeed/3,toward[1]*windSpeed/3],visibility:.85,daylight:.7,wet:.1,readingRange:9,
  air:{source:"simulated",observedAt:start,temperature,windSpeed,windGust:windSpeed*1.4,windToward:toward,rain:0,snow:.2,visibility:9000,thunder:false,freezing:temperature<=0,wet:.1,snowCover:.05}});
const calm=reading(3,[.6,.8],8),breezy=reading(5,[-.8,.6],4);

async function three(){
  const T=await import("../../data/robots-10/three.module.min.js");
  const {geometry:buffers}=await import("../../scripts/model_loader.js");
  const file=name=>new URL("../../assets/models/"+name+".json",import.meta.url);
  const assets=new Map(GROUND_MODELS.filter(name=>existsSync(file(name))).map(name=>{
    const data=JSON.parse(readFileSync(file(name)));
    return [name,{geometry:buffers(T,data),materials:[],source:data.source??null}];
  }));
  return {T,assets};
}

function mappedCity(name="Chicago"){
  const places=placeIndex(json("assets/places.json")),named=places(name);
  const request=cityRequest(json("assets/cities/index.json").cities,name,named,places.population);
  const layer=JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/"+request.city.slug+".json.gz",import.meta.url))));
  return {request,layer};
}

function cityWorld({T,assets},{request,layer},options={},camera=new T.PerspectiveCamera(39,4/3,.1,4000)){
  const site=citySiteFor(layer,request,manifest,options.seed??request.seed);
  camera.position.set(site.start[0],400,site.start[1]);camera.lookAt(site.start[0],0,site.start[1]);camera.updateMatrixWorld();
  return createWorld({T,site,assets,parent:new T.Group(),host:{clientWidth:800,clientHeight:600},camera,start,drones:6,...options});
}

function drawing(T,world){
  const unit=new T.BoxGeometry(1,1,1);
  const paint=color=>color instanceof T.Material?color:new T.MeshBasicMaterial({color});
  const block=(parent,x,y,z,w,h,d,color)=>{const m=new T.Mesh(unit,paint(color));m.position.set(x,y,z);m.scale.set(w,h,d);parent.add(m);return m;};
  const cyl=(parent,x,y,z,r,h,color)=>{const m=new T.Mesh(new T.CylinderGeometry(r,r,h,8),paint(color));m.position.set(x,y,z);parent.add(m);return m;};
  globalThis.document={createElement:()=>({width:0,height:0,getContext:()=>({fillStyle:"",fillRect(){}})})};
  try{
    return createDrone({T,block,cyl,scene:new T.Scene(),site:world.site,pose:{x:0,y:0,z:0,yaw:world.core.yaw},random:null,record:()=>{},report:()=>{},
      asset:null,chargerAsset:()=>null,count:world.core.poses.length,core:world.core});
  }finally{delete globalThis.document;}
}

function pageLoop(T,world,frames,rate,camera,{weather=[]}={}){
  const drone=drawing(T,world),watch=watchWorld(world),target=seconds*STEPS_PER_SECOND,changes=[...weather];
  const sim=()=>JSON.stringify(world.core.poses);
  const [x0,z0]=world.site.start,scale=world.site.city.scale;
  for(let k=0;world.count<target;k++){
    const dt=frames[k%frames.length],turn=k/90,reach=(30+900*(k%600)/600)*scale;
    camera.position.set(x0+Math.cos(turn)*reach,(20+380*(k%300)/300)*scale,z0+Math.sin(turn)*reach);
    camera.lookAt(x0+Math.cos(turn*3)*200*scale,0,z0);camera.updateMatrixWorld();
    if(k%400===0)world.ground.follow(k/400%world.ground.machines.length);
    while(changes.length&&world.time()>=changes[0].at)world.offerWeather(changes.shift().reading);
    const {steps,alpha}=world.advance(dt,rate);
    const before=sim();
    drone.draw(alpha,dt);
    if(!steps)world.ground?.tick(0);
    assert.equal(sim(),before,"drawing moved a simulated drone");
  }
  const record=watch.finish(seconds);
  record.tables.trips=record.tables.trips.filter(trip=>trip[0]<=seconds);
  return record;
}

test("a frame owes whole steps of 1/60 s: the rate only makes them come sooner, a long frame is cut at 0.1 s, and what is left over draws between the last two steps",()=>{
  let carry=0,steps=[],alphas=[];
  for(let k=0;k<120;k++){const owed=stepsFor(carry,1/120,1);carry=owed.carry;steps.push(owed.steps);alphas.push(owed.carry);}
  assert.equal(steps.reduce((a,b)=>a+b,0),60);
  assert.deepEqual(steps.slice(0,6),[0,1,0,1,0,1]);
  assert.ok(alphas.every(a=>a>=0&&a<1));
  assert.ok(Math.abs(alphas[0]-.5)<1e-9,"half a step is owed after half a step of wall time");
  carry=0;const four=[];
  for(let k=0;k<60;k++){const owed=stepsFor(carry,1/60,4);carry=owed.carry;four.push(owed.steps);}
  assert.ok(four.every(n=>n===4),"rate 4 at 60 Hz runs four steps a frame");
  assert.equal(stepsFor(0,.5,1).steps,6,"a stalled half second runs only 0.1 s of steps");
  assert.equal(stepsFor(0,-1,1).steps,0);
});

test("the planner's clock counts looks, so a slice ends after the same work on any machine",()=>{
  const counting=countingTimer(PLANNER.looks);
  const begun=counting.timer(),until=begun+counting.sliceMs;
  while(counting.timer()<until);
  assert.equal(counting.looks()-begun,PLANNER.looks);
});

test("a person's order is planned with twice the looks of a step until its plan is in, and an ask that starts no plan lets go within a tenth of a second",()=>{
  const usual=countingTimer(PLANNER.looks,PLANNER.asked);
  const slice=timer=>{const until=timer.timer()+timer.sliceMs;let n=0;while(timer.timer()<until)n++;return n+1;};
  assert.equal(slice(usual),PLANNER.looks);
  usual.press(true);
  assert.equal(slice(usual),PLANNER.asked);
  usual.press(false);
  assert.equal(slice(usual),PLANNER.looks);
  assert.throws(()=>countingTimer(6,40),/whole multiple/);
  const seed=11,site=prepareSite(expedition("camp",seed,"medium",LW.rng(seed),manifest,{}));
  const world=createWorld({T:null,site,assets:new Map(),parent:null,host:{clientWidth:0,clientHeight:0},camera:null,start});
  world.run(20);
  world.ask(()=>null);
  assert.ok(world.asking);
  for(let k=0;k<=PLANNER.askedSteps;k++)world.step();
  assert.ok(!world.asking,"an ask that plans nothing lets go");
});

test("one seeded Chicago episode with the page's own values gives the same rows, trips and tracks from the recorder with a still camera and from the page's frame loop with a roaming camera that follows one machine after another, at 120 Hz, at 60 Hz with rate 4 and under uneven frames at rate 2, and drawing never moves a machine",async()=>{
  const kit=await three(),city=mappedCity(),change=[{at:90.5,reading:breezy}];
  const recorded=recordWorld(cityWorld(kit,city,{weather:calm}),{seconds,weather:change});
  const loops=[[[1/120],1],[[1/60],4],[[1/60,1/30,.1,.05,1/120,.2],2]].map(([frames,rate])=>{
    const camera=new kit.T.PerspectiveCamera(39,4/3,.1,4000);
    return pageLoop(kit.T,cityWorld(kit,city,{weather:calm},camera),frames,rate,camera,{weather:change});
  });
  for(const page of loops){
    assert.deepEqual(page.header,recorded.header);
    assert.deepEqual(page.tables.ground,recorded.tables.ground);
    assert.deepEqual(page.tables.tracks,recorded.tables.tracks);
    assert.deepEqual(page.tables.trips,recorded.tables.trips);
    assert.deepEqual(page.tables.weather,recorded.tables.weather);
  }
  assert.deepEqual(recorded.header.world.weather,calm,"the weather at the start is in the header");
  assert.deepEqual(recorded.tables.weather,[[91,breezy]],"a change offered at 90.5 s is taken and recorded at the next whole second");
  const {ground,tracks,trips}=recorded.tables;
  assert.deepEqual(Object.keys(ground),["R1","R2","R3","W1","W2"]);
  assert.deepEqual(Object.keys(tracks),["D1","D2","D3","D4","D5","D6","R1","R2","R3","W1","W2"]);
  for(const rows of Object.values(ground))assert.deepEqual(rows.map(row=>row[at("t")]),Array.from({length:seconds},(_,k)=>k+1),"rows fall on whole fleet seconds");
  const rows=Object.values(ground).flat();
  assert.ok(rows.some(row=>row[at("people_near")]>0),"somebody is met");
  assert.ok(rows.some(row=>row[at("stage")]===1)&&rows.some(row=>row[at("stage")]===0),"a ground machine is sent for a parcel");
  assert.ok(trips.filter(trip=>trip[3]==="delivered").length>=2,"deliveries are made");
  assert.ok(rows.some(row=>row[at("crossing_change")]>0)&&rows.some(row=>row[at("cars_near")]>0),"crossings and cars are sensed");
  assert.ok(rows.some(row=>row[at("n0_kind")]===1&&row[at("n0_vf")]!==0),"some person's velocity is sensed");
  assert.ok(rows.some(row=>row[at("n0_kind")]!==0&&row[at("n0_vf")]===0&&row[at("n0_vs")]===0),"some body is sensed before its second sighting, with no velocity");
  assert.ok(city.request.population>0);
  assert.equal(recorded.header.world.site.population,city.request.population);
  assert.equal(recorded.header.world.seed,city.request.seed);
  assert.equal(recorded.header.scans,0,"no drone scanned, so no frame could change what happened");
  assert.equal(recorded.header.world.vision.frames,"blank");
  assert.equal(recorded.header.world.start,start);
  assert.ok(isWorldRecord(JSON.parse(JSON.stringify(recorded))));
});

test("the setup's variable parts make another episode and the header says which: another seed or another starting charge",async()=>{
  const kit=await three(),city=mappedCity(),short=20;
  const base=recordWorld(cityWorld(kit,city),{seconds:short});
  const levels=[40,45,50,55,60,65];
  const charged=recordWorld(cityWorld(kit,city,{charge:{drones:levels}}),{seconds:short});
  const reseeded=recordWorld(cityWorld(kit,city,{seed:city.request.seed+1}),{seconds:short});
  assert.deepEqual(charged.header.world.charge.drones,levels);
  assert.notDeepEqual(charged.tables.tracks.D1.map(row=>row[5]),base.tables.tracks.D1.map(row=>row[5]));
  assert.equal(reseeded.header.world.seed,city.request.seed+1);
  assert.notDeepEqual(reseeded.header.world.charge.ground,base.header.world.charge.ground);
});

test("in Chicago a person's order to a flying drone is planned within half a second with more looks per step, and the asking ends when its plan is in",async()=>{
  const kit=await three(),city=mappedCity(),world=cityWorld(kit,city),fleet=world.core.fleet;
  world.run(60);
  const flying=fleet.velocities.findIndex(v=>Math.hypot(v.x,v.y,v.z)>0);
  assert.ok(flying>=0,"a drone is flying");
  const spot=world.site.points.find(p=>Number.isFinite(p.x));
  assert.equal(world.ask(()=>fleet.sendTo([flying+1],spot.x,spot.z,"asked")),null);
  let steps=0,looked=0;
  while(world.asking&&steps<120){const before=world.looks();world.step();steps++;looked+=world.looks()-before;}
  assert.ok(looked>PLANNER.asked,"the plan took several asked slices ("+looked+" looks)");
  assert.ok(steps<=30,"the asked plan was in after "+steps+" steps");
  world.dispose();
});

test("a weather reading is taken at the next whole fleet second, told with it as a copy, and an unchanged reading is not told",()=>{
  const seed=11,site=prepareSite(expedition("camp",seed,"medium",LW.rng(seed),manifest,{}));
  const offered=reading(5,[1,0],4),first=structuredClone(calm),told=[];
  const world=createWorld({T:null,site,assets:new Map(),parent:null,host:{clientWidth:0,clientHeight:0},camera:null,start,weather:first});
  world.onWeather((second,weather)=>told.push([second,weather]));
  first.air.windSpeed=77;
  world.run(20.3);
  world.offerWeather(offered);
  offered.air.windSpeed=99;
  while(world.count<21*STEPS_PER_SECOND-1){world.step();assert.deepEqual(world.weather,calm,"nothing changes before the whole second");}
  world.step();
  const taken=reading(5,[1,0],4);
  assert.deepEqual(world.weather,taken,"the reading as it was offered, not as it was changed afterwards");
  world.weather.air.windSpeed=42;
  assert.deepEqual(world.weather,taken,"nobody outside can change the world's weather by reference");
  world.offerWeather(reading(5,[1,0],4));
  world.run(25);
  assert.deepEqual(told,[[21,taken]]);
  assert.deepEqual(world.header.weather,calm);
});

test("the drones fly in the world's own weather, so a wind taken at a whole second moves them from then on and not before",()=>{
  const seed=11,episode=change=>{
    const site=prepareSite(expedition("camp",seed,"medium",LW.rng(seed),manifest,{}));
    const world=createWorld({T:null,site,assets:new Map(),parent:null,host:{clientWidth:0,clientHeight:0},camera:null,start,weather:calm});
    const charges=()=>world.core.poses.map((_,i)=>world.core.energy.charge(i));
    world.run(20.3);
    if(change)world.offerWeather(change);
    world.run(21);
    const before=charges(),air=world.core.energy.air;
    world.run(40);
    return {before,air,after:charges(),later:world.core.energy.air};
  };
  const still=episode(null),windy=episode(reading(9,[1,0],-5));
  assert.deepEqual(windy.before,still.before);
  assert.deepEqual([still.air,windy.air],[calm.air,calm.air]);
  assert.deepEqual(windy.later,reading(9,[1,0],-5).air);
  assert.notDeepEqual(windy.after,still.after);
});

test("the page offers its sky's weather to the world on every frame and hands the drones no other air",()=>{
  const page=readFileSync(new URL("../../scripts/world_lab.html",import.meta.url),"utf8");
  const call=page.slice(page.indexOf("worldModule.createWorld("),page.indexOf("});",page.indexOf("worldModule.createWorld(")));
  assert.ok(call.includes("weather:world.weather")&&!call.includes("air:"),call);
  assert.match(page,/fleetWorld\.offerWeather\(world\.weather\);\s*const \{steps,alpha\}=fleetWorld\.advance\(dt,flightRate\);/);
});

test("while drones scan, the world shows them the latest frame every six steps, whatever the frame rate",()=>{
  const seed=11,site=prepareSite(expedition("camp",seed,"medium",LW.rng(seed),manifest,{}));
  const seen=[];
  const world=createWorld({T:null,site,assets:new Map(),parent:null,host:{clientWidth:0,clientHeight:0},camera:null,start,eyes:()=>{seen.push(world.count);return null;}});
  for(let k=0;k<400;k++)world.advance([1/120,1/30,.07][k%3],k%2?4:1);
  assert.ok(seen.length>3,"the camp survey scans");
  assert.equal(world.scans,seen.length);
  assert.ok(world.header.vision.pads>0&&world.header.vision.frames==="drawn by the page");
  assert.ok(seen.every(count=>count%LOOK_STEPS===0));
  assert.equal(world.ground,null);
});

test("a reader refuses a record of another version, an unknown table or other fields, and accepts its own",()=>{
  const header={world:{},seconds:1,scans:0,tables:TABLES},tables={ground:{},tracks:{},trips:[],weather:[]};
  const record={format:"minimac-world-record",version:RECORD_VERSION,header,tables};
  assert.equal(RECORD_VERSION,2);
  assert.ok(isWorldRecord(record));
  for(const version of [1,RECORD_VERSION+1])assert.throws(()=>isWorldRecord({...record,version}),/version/);
  assert.throws(()=>isWorldRecord({...record,tables:{...tables,drones:{}}}),/unknown table drones/);
  assert.throws(()=>isWorldRecord({...record,header:{...header,tables:{...TABLES,ground:{...TABLES.ground,fields:[...TABLES.ground.fields,"extra"]}}}}),/fields/);
  assert.throws(()=>isWorldRecord({...record,header:{...header,tables:{...TABLES,trips:{...TABLES.trips,privileged:[]}}}}),/privileged/);
  assert.throws(()=>isWorldRecord({format:"other"}),/not a world record/);
});

test("a model that answers in 0.3 s of wall time is on time at rate 1 and late at rate 4, and the world's rows, tracks and trips are the same at both",async()=>{
  const kit=await three(),city=mappedCity(),span=40,delay=.3;
  const play=rate=>{
    const world=cityWorld(kit,city),watch=watchWorld(world),due=[];
    const worker={onmessage:null,onerror:null,terminate(){},postMessage(message){if(message.type==="predict")due.push({at:wall+delay,key:message.key,rows:message.rows.length});}};
    let wall=0;
    const model=startModel({worker:()=>worker,timer:()=>0,cancel:()=>{}});
    worker.onmessage({data:{type:"ready",bytes:1,experts:0,expertTotal:101,world:{features:[...workerFields],outcomes:["seconds","energy"],latent:4}}});
    const senses=senseGround(world.ground,{clock:world.time});
    world.onSecond(()=>model.look(world.time(),senses.tick()));
    while(world.count<span*STEPS_PER_SECOND){
      wall+=1/60;
      world.advance(1/60,rate);
      while(due.length&&due[0].at<=wall){const {key,rows}=due.shift();worker.onmessage({data:{type:"predicted",key,outcomes:Array.from({length:rows},()=>[30,1])}});}
    }
    const record=watch.finish(span);
    record.tables.trips=record.tables.trips.filter(trip=>trip[0]<=span);
    world.dispose();
    return {record,looks:model.looks()};
  };
  const slow=play(1),fast=play(4);
  assert.deepEqual(fast.record,slow.record);
  assert.ok(slow.looks.onTime>=span-2&&slow.looks.late===0,JSON.stringify(slow.looks));
  assert.ok(fast.looks.onTime===0&&fast.looks.late>=span/3,JSON.stringify(fast.looks));
  assert.equal(fast.looks.onTime+fast.looks.planner,span-1,"at rate 4 every second after the first look is left to the planner and counted");
  assert.equal(slow.looks.machines.length,5);
});

for(const cityName of ["New York","Chicago"])test(cityName+" searches all parcel pads while deliveries keep moving",async()=>{
  const events=[],world=cityWorld(await three(),mappedCity(cityName),{record:event=>events.push(event)});
  try{
    world.run(30);
    const fleet=world.core.fleet;
    world.ask(()=>fleet.send("Find the purple parcel"));
    world.run(300);
    const scans=events.filter(e=>e.event==="scan"&&e.expected===135);
    assert.ok(scans.length>0,"a search should not wait for the entire delivery fleet");
    const pads=world.core.space.pads;
    assert.equal(pads.length,6);
    for(const p of pads)assert.ok(scans.some(({xyz:[x,y,z]})=>Math.hypot(x-p.x,y-p.y,z-p.z)<.02),"every pad inspected");
    assert.ok(scans.every(e=>e.observed===null&&e.frames===5),"blank frames are inconclusive");
    assert.ok(!events.some(e=>e.event==="confirmed"));
    assert.ok(events.some(e=>e.event==="delivered"));
  }finally{world.dispose();}
});
