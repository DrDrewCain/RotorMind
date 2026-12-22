import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {expedition,labelCells,vehicleCommand,worldRequest,understands} from "../../scripts/flight.js";
import {placeChargers} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds} from "../../scripts/delivery.js";
import {createDrone} from "../../scripts/drone.js";
import {createLedger} from "../../scripts/ledger.js";
import {createDecisionKeeper} from "../../scripts/decision_keeper.js";
import {reasonFor,UNEXPLAINED} from "../../scripts/decision_view.js";
import {createTalk} from "../../scripts/vehicle_talk.js";
import {natural,causeWords,changeWords} from "../../scripts/vehicle_replies.js";
import {answeredFirst,mayNameWorld,readAfter} from "../../scripts/plain_command.js";
import * as LW from "../../scripts/living_world.js";

const T=await import("../../data/robots-10/three.module.min.js");
const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const page=readFileSync(new URL("../../scripts/world_lab.html",import.meta.url),"utf8");
const made=()=>({model:"06ca99e4da0c4bda9308257d19ddfb2f299240a8f3373df3948575e06e5f5357",lessons:0,learner:1,physics:1,planner:1,seed:null});
const settle=()=>new Promise(resolve=>setImmediate(resolve));

function rover(id,{x,z}){
  const machine={id,kind:"rover",air:false,speed:2,payload:20,range:5000,whPerKm:1,busy:false,charge:90,told:null,pose:()=>({x,y:0,z,yaw:0}),
    routeTo:(point,from)=>{const length=Math.hypot(point.x-from.x,point.z-from.z);return {length,seconds:length/2,climb:0,energy:length*.01,spare:90-length*.02-12};},
    assign(job,told){machine.busy=true;machine.told=told;return true;}};
  return machine;
}

function lab({watching=true,followed="D1",failing=false,extra=[]}={}){
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const unit=new T.BoxGeometry(1,1,1),paint=color=>color instanceof T.Material?color:new T.MeshBasicMaterial({color});
  const block=(parent,x,y,z,w,h,d,color)=>{const m=new T.Mesh(unit,paint(color));m.position.set(x,y,z);m.scale.set(w,h,d);parent.add(m);return m;};
  const cyl=(parent,x,y,z,r,h,color)=>{const m=new T.Mesh(new T.CylinderGeometry(r,r,h,8),paint(color));m.position.set(x,y,z);parent.add(m);return m;};
  const said=[],rows=[],values=new Map(),view={watching,followed};
  const keeper=createDecisionKeeper({store:{add:()=>Promise.resolve("added")},visit:"0123456789abcdef0123456789abcdef",made});
  let drone=null;
  const talk=createTalk({fleet:()=>drone,followed:()=>view.followed,watching:()=>view.watching,decisions:keeper,say:line=>{if(failing)throw Error("no sound");said.push(line);}});
  const record=row=>{rows.push(row);if(row.event==="dispatch")keeper.dispatched(row);talk.record(row);};
  globalThis.document={createElement:()=>({width:0,height:0,getContext:()=>({fillStyle:"",fillRect(){}})})};
  drone=createDrone({T,block,cyl,scene:new T.Scene(),site,pose:{x:site.start[0],y:0,z:site.start[1],yaw:0},random:LW.rng(LW.hash(site.seed,"parcels")),record,report:()=>{},asset:null,chargerAsset:()=>null,count:6});
  delete globalThis.document;
  const books=createLedger({place:"talk",vehicles:drone.poses.map((_,i)=>({id:"D"+(i+1),kind:"drone"})),store:{get:key=>values.get(key)??null,set:(key,value)=>values.set(key,value)},now:()=>0});
  drone.ledger={...books,record:event=>{const result=books.record(event);keeper.booked(event);return result;}};
  for(const machine of extra)drone.join(machine,(x,z)=>({x,z,d:.5,metres:2}));
  keeper.use("camp",{kindOf:id=>drone.vehicles.find(one=>one.id===id)?.kind??null,air:()=>null,scale:1});
  const pickup=site.points.find(point=>point.role==="pickup"),drop=site.points.find(point=>point.role==="drop");
  const deliver=(id,changes={})=>drone.deliver({id,from:pickup,to:drop,parcel:parcelKinds[0],payload:parcelKinds[0].kg,due:3600,placed:"auto",...changes});
  const elements=new Map(["notice","instruction","command"].map(name=>[name,{hidden:true,textContent:"",value:"",select(){this.selected=true;},blur(){}}]));
  const from=page.indexOf("function sendCommand(text){"),to=page.indexOf("let changing=false;"),begin=page.indexOf("async function obeyText(text){"),end=page.indexOf('$("command").onsubmit=');
  assert.ok(from>0&&to>from&&begin>to&&end>begin);
  const worlds=[],own={rows};
  const obeyText=new Function("$","put","drone","site","state","droneModule","talk","answeredFirst","mayNameWorld","readAfter","gazetteer","switchWorld","own",
    "let trackRobot=false,acceptedCommand=false;own.hear=row=>{if(row.event==='command')acceptedCommand=true;if(row.event==='rejected')acceptedCommand=false;};"+page.slice(from,to)+page.slice(begin,end)+"return obeyText;")(
    name=>elements.get(name),(name,text)=>{elements.get(name).textContent=text;},drone,site,{busy:false},{vehicleCommand,worldRequest,understands},talk,answeredFirst,mayNameWorld,readAfter,Promise.resolve(()=>null),async request=>{worlds.push(request);},own);
  const push=rows.push.bind(rows);
  rows.push=row=>{own.hear(row);return push(row);};
  async function hear(text){
    const start=rows.length,first=said.length;
    elements.get("notice").hidden=true;
    await obeyText(text);
    return {rows:rows.slice(start),said:said.slice(first),notice:elements.get("notice").hidden?null:elements.get("notice").textContent};
  }
  const packages=drone.core.packages.map(({x,z,color:[colour]})=>({x,z,colour}));
  const nearest=index=>packages.reduce((best,one)=>Math.hypot(one.x-drone.poses[index].x,one.z-drone.poses[index].z)<Math.hypot(best.x-drone.poses[index].x,best.z-drone.poses[index].z)?one:best);
  return {site,drone,said,rows,keeper,hear,deliver,view,packages,nearest,pickup,drop,worlds,talk};
}
const moved=rows=>rows.filter(row=>row.event==="dispatch"||row.event==="command"||row.event==="charge");

test("head to the parcel sends the followed drone to the nearest one and says which and why",async()=>{
  const s=lab({followed:"D2"}),near=s.nearest(1);
  const {said,rows}=await s.hear("head to the parcel");
  const errand=s.drone.errands.find(one=>one.index===1);
  assert.equal(errand.label,"the "+near.colour+" parcel");
  assert.ok(Math.hypot(errand.point.x-near.x,errand.point.z-near.z)<1e-6);
  assert.deepEqual(rows.filter(row=>row.event==="dispatch").map(row=>row.drone),[2]);
  assert.equal(said.length,1);
  assert.equal(said[0].by,"D2");
  assert.match(said[0].text,new RegExp("^I'm flying to the "+near.colour+" parcel, \\d+ metres? away\\. I had none assigned, and it is the nearest of "+s.packages.length+" waiting\\.$"));
});

test("a named drone and a colour are both kept to, and an absent colour is said to be absent",async()=>{
  const s=lab();
  const {colour}=s.packages.at(-1);
  await s.hear("D3, please head to the "+colour+" parcel");
  assert.equal(s.drone.errands.find(one=>one.index===2).label,"the "+colour+" parcel");
  s.drone.core.packages.splice(s.drone.core.packages.findIndex(({color})=>color[0]===colour),1);
  const {said,rows}=await s.hear("D4, go get the "+colour+" parcel");
  assert.equal(said[0].text,"There is no "+colour+" parcel here.");
  assert.deepEqual(moved(rows),[]);
  s.drone.core.packages.length=0;
  assert.equal((await s.hear("D4, head to the parcel")).said[0].text,"There is no parcel waiting here.");
});

test("a drone that already has a parcel keeps its delivery, and says so",async()=>{
  const s=lab();
  s.deliver("P1");
  const holder=s.drone.errands.find(one=>one.id==="P1"),id="D"+(holder.index+1);
  const {said,rows}=await s.hear(id+", head to the parcel");
  assert.deepEqual(moved(rows),[]);
  assert.equal(said[0].text,"I'm already assigned the parcel at "+s.pickup.name+", so I'm keeping to that one.");
  assert.equal((await s.hear(id+", deliver it")).said[0].text,"I still have to collect it at "+s.pickup.name+". Then I'll take it to "+s.drop.name+".");
  assert.equal((await s.hear(id+", where are you going?")).said[0].text,"I'm flying to "+s.pickup.name+" to collect a parcel for "+s.drop.name+".");
  assert.equal(s.drone.errands.find(one=>one.id==="P1").index,holder.index);
});

test("why is answered with the planner's own recorded reason, and with the plain gap when there is none",async()=>{
  const s=lab();
  s.deliver("P1");
  const id="D"+(s.drone.errands.find(one=>one.id==="P1").index+1),entry=s.keeper.find("P1",id);
  const reason=natural(reasonFor(entry.decision).sentence);
  const answer=(await s.hear("why did "+id+" do that?")).said[0];
  assert.equal(answer.by,id);
  assert.ok(answer.text.endsWith("The planner chose me. "+reason),answer.text);
  assert.doesNotMatch(answer.text,/RotorMind|MiniMac/);
  s.keeper.use("camp",{kindOf:()=>"drone",air:()=>null,scale:1});
  assert.ok((await s.hear(id+", why are you going there?")).said[0].text.endsWith(UNEXPLAINED));
  const idle=["D1","D2","D3","D4","D5","D6"].find(one=>one!==id);
  assert.equal((await s.hear(idle+", why did you do that?")).said[0].text,"I'm surveying with the fleet. "+UNEXPLAINED);
});

test("an order given by a person is explained as that, never as the planner's choice",async()=>{
  const s=lab();
  await s.hear("D3, head to the parcel");
  assert.match((await s.hear("D3, why are you going there?")).said[0].text,/^You sent me to the \w+ parcel\.$/);
  await s.hear("D3, go charge");
  assert.equal((await s.hear("D3, why did you do that?")).said[0].text,"You sent me to charge.");
});

test("negated orders and questions move nothing, even when they name a place or a world",async()=>{
  const s=lab();
  for(const text of ["don't head to the parcel","D3, don't go home","please don't stop","why did you go to the river?","what are you doing?","never go to the forest"]){
    const {rows,said}=await s.hear(text);
    assert.deepEqual(rows,[],text);
    assert.equal(said.length,1,text);
  }
  assert.deepEqual(s.worlds,[]);
  assert.equal(s.drone.errands.length,0);
  assert.equal(s.drone.stopped,false);
});

test("come back, hold on, carry on and go charge do what the known orders do",async()=>{
  const s=lab({followed:"D2"});
  assert.equal((await s.hear("come back")).said[0].text,"I'm flying home because you asked.");
  assert.deepEqual(s.drone.errands.map(one=>[one.index,one.kind]),[[1,"home"]]);
  assert.equal((await s.hear("D4 hold on")).said[0].text,"I'm holding here because you asked.");
  assert.equal(s.drone.errands.find(one=>one.index===3).kind,"hold");
  assert.equal((await s.hear("D4 carry on")).said[0].text,"I'm surveying with the fleet again because you asked.");
  assert.ok(!s.drone.errands.some(one=>one.index===3));
  assert.equal((await s.hear("hold on")).said[0].text,"We're holding because you asked.");
  assert.equal(s.drone.stopped,true);
  assert.match((await s.hear("D4 carry on")).said[0].text,/^The whole fleet is stopped/);
  assert.equal(s.drone.stopped,true);
  assert.match((await s.hear("carry on")).said[0].text,/^We're carrying on/);
  assert.equal(s.drone.stopped,false);
  await s.hear("go charge");
  assert.ok(["to charger","queued","charging"].includes(s.drone.energy.drones[1]));
});

const fly=(s,seconds,done=()=>false)=>{for(let n=0;n<seconds*60&&!done();n++)s.drone.tick(1/60);};

test("keep going leaves a trip alone while it is flown, and releases a drone that has arrived",async()=>{
  for(const [sent,doing,label] of [["D3 go to north grove","I'm flying to north grove.","north grove"],["D3 come home","I'm flying home.","Home"]])for(const words of ["keep going","carry on","continue","proceed","go ahead"]){
    const s=lab();
    await s.hear(sent);
    const {rows,said}=await s.hear("D3, "+words);
    assert.deepEqual(rows,[],sent+", "+words);
    assert.equal(said[0].text,"Nothing is holding me up. "+doing,sent+", "+words);
    assert.equal(s.drone.errands.find(one=>one.index===2)?.label,label);
  }
  const s=lab(),errand=()=>s.drone.errands.find(one=>one.index===2);
  await s.hear("D3 come home");
  fly(s,120,()=>errand().arrived);
  assert.equal(errand().arrived,true);
  assert.equal((await s.hear("D3, keep going")).said[0].text,"I'm surveying with the fleet again because you asked.");
  assert.equal(errand(),undefined);
});

const blank=new Uint8ClampedArray(160*96*4);
function labelled(id){
  const pixels=new Uint8ClampedArray(160*96*4),cells=labelCells(id).map(colour=>[1,3,5].map(at=>parseInt(colour.slice(at,at+2),16)));
  for(let y=0;y<36;y++)for(let x=0;x<36;x++)pixels.set([...cells[6*Math.floor(y/6)+Math.floor(x/6)],255],((30+y)*160+x+62)*4);
  return pixels;
}
const doing=async(s,id)=>(await s.hear(id+", what are you doing?")).said[0].text;
const settled=s=>s.rows.some(row=>row.event==="arrived"&&row.drone===undefined);
const idle=s=>["D1","D2","D3","D4","D5","D6"].filter(id=>!s.drone.errands.some(one=>"D"+(one.index+1)===id)&&["working","charged"].includes(s.drone.energy.drones[Number(id.slice(1))-1]));

test("once the fleet has flown home or to a place, its drones say they are there until the next order for all",async()=>{
  for(const [command,going,there,all] of [["fly home","I'm flying home with the fleet.","I'm home, as the fleet was ordered.","We're home."],["go to north grove","I'm flying to north grove with the fleet.","I'm at north grove, as the fleet was ordered.","We're at north grove."]]){
    const s=lab();
    fly(s,8);
    await s.hear(command);
    const [first]=idle(s);
    assert.equal(await doing(s,first),going);
    assert.ok((fly(s,240,()=>settled(s)),settled(s)),command);
    const [id]=idle(s);
    assert.equal(await doing(s,id),there);
    assert.ok((await s.hear("everyone, what are you doing?")).said[0].text.startsWith(all),(await s.hear("everyone, what are you doing?")).said[0].text);
    await s.hear("survey");
    fly(s,2);
    assert.equal(await doing(s,idle(s)[0]),"I'm surveying with the fleet.");
  }
});

test("a parcel that is found is said to be found and watched, and looked for again only once it is lost",async()=>{
  const s=lab(),red=s.drone.core.packages.map(({color})=>color).find(([colour])=>colour==="red")[2];
  const look=pixels=>{fly(s,240,()=>s.drone.scanning);assert.ok(s.drone.scanning);const seen=s.drone.cameraIndex;while(s.drone.scanning)s.drone.observe(s.drone.cameraIndex===seen?pixels:blank,160,96);};
  await s.hear("find the red parcel");
  assert.equal(await doing(s,idle(s)[0]),"I'm looking for the red parcel with the fleet.");
  look(labelled(red));
  const found=s.rows.find(row=>row.event==="confirmed"),watcher="D"+found.drone;
  assert.equal(await doing(s,watcher),"I've found the red parcel, and I'm watching it.");
  const other=idle(s).find(id=>id!==watcher);
  assert.equal(await doing(s,other),"I'm with the fleet. Drone "+found.drone+" has found the red parcel and is watching it.");
  assert.equal((await s.hear("everyone, what are you doing?")).said[0].text,"We've found the red parcel, and Drone "+found.drone+" is watching it. Name one vehicle to ask it more.");
  while(!s.rows.some(row=>row.event==="lost"))look(blank);
  assert.equal(await doing(s,other),"I'm looking for the red parcel with the fleet.");
  look(labelled(red));
  await s.hear("survey");
  assert.equal(await doing(s,watcher),"I'm surveying with the fleet.");
});

test("orders the simulator already took reach it unchanged, and are answered",async()=>{
  for(const text of ["fly home","survey","find the red parcel","head to the red parcel","D3 go recharge","D5 come home","D2 stop","all drones recharge","up 2 m","go to north grove","stop"]){
    const s=lab(),plain=lab();
    const {rows,said}=await s.hear(text),start=plain.rows.length;
    plain.drone.send(text);
    assert.deepEqual(rows,plain.rows.slice(start),text);
    assert.equal(said.length,1,text);
  }
  const s=lab();
  await s.hear("a large spider biome");
  assert.deepEqual(s.worlds,[{kind:"spider",size:"large"}]);
});

test("a refusal is spoken in the fleet's own words, as shown in the notice",async()=>{
  const s=lab();
  const {said,notice}=await s.hear("D9 come home");
  assert.equal(notice,"There is no D9; this fleet has 6 drones");
  assert.deepEqual([said[0].text,said[0].shown,said[0].by],["There is no Drone 9; this fleet has 6 drones",false,null]);
  const unknown=await s.hear("juggle some eggs");
  assert.equal(unknown.said[0].text,natural(unknown.notice));
  assert.match((await s.hear("could you go to the north grove please")).said[0].text,/^We're flying to north grove because you asked\.$/);
});

test("an order for a drone never rebuilds the world, however it ends",async()=>{
  for(const text of ["send D3 to depot","D3 to city hall","all drones to lake","D3 to drop point"]){
    const s=lab(),old=lab().drone.send(text),{rows,notice}=await s.hear(text);
    assert.deepEqual(s.worlds,[],text);
    assert.equal(notice,old,text);
    assert.deepEqual(moved(rows),[],text);
  }
});

const NEVER_A_WORLD=["I don't want you to go to the lake","let's not go to the river","why didn't you go to the river?","are you going to the forest?","D3, please go to the river","rover 1, go to the lake",
  "you don't have to go to the forest","why can't you go to the lake?","D3, could you go to the lake","drone three, go to the river","tell D3 to go to the forest"];
const NEVER_A_WORLD_EITHER=["we shouldn't be anywhere near the canyon","there's no need to visit the desert","avoid the valley","stay away from the village","is the harbour far from here?","how long until the beach?","did anyone see the warehouse?",
  "you went over the island, right?","have the courier drive up the mountain","walker number two should be by the depot","I'd like R2 at the factory","could the second drone fly over the ocean","somebody said drone 4 is in the desert","send it to the canyon"];

test("text that names a vehicle, refuses or asks never rebuilds the world",async()=>{
  const s=lab();
  for(const text of [...NEVER_A_WORLD,...NEVER_A_WORLD_EITHER]){
    const {said,rows}=await s.hear(text);
    assert.deepEqual(s.worlds,[],text);
    assert.equal(said.length,1,text);
    if(/n't|not/.test(text))assert.deepEqual(moved(rows),[],text);
  }
});

test("a plain request for a world still builds it, however politely it is asked",async()=>{
  for(const [text,kind] of [["a forest","camp"],["show me a desert","canyon"],["can you show me a forest?","camp"],["I want you to build a beach please","coast"],["could we have a valley","valley"],["if you don't mind, make it a factory","workshop"],
    ["a drone depot","yard"],["a river without a bridge","camp"],["take me to the lake","synevyr"],["how about a canyon?","canyon"],["the biggest warehouse you can make","racking"]]){
    const s=lab();
    await s.hear(text);
    assert.deepEqual(s.worlds.map(world=>world.kind),[kind],text);
  }
});

test("an error that says what to choose is still the answer",async()=>{
  const s=lab();
  s.site.tags[0]=s.site.tags[1]="box";
  assert.match((await s.hear("fly to the box")).notice,/^Choose box 1–\d+ or nearest box$/);
  s.drone.space.pads.length=0;
  const {notice,rows}=await s.hear("find the red parcel");
  assert.equal(notice,"That parcel is absent from this site");
  assert.deepEqual(rows.map(row=>row.event),["unrecognized"]);
});

test("only the followed vehicle speaks up by itself, once per change, from its new job to its delivery",async()=>{
  const probe=lab();
  probe.deliver("P1");
  const id="D"+(probe.drone.errands.find(one=>one.id==="P1").index+1);
  for(const view of [{watching:false,followed:id},{followed:id==="D1"?"D2":"D1"}]){
    const quiet=lab(view);
    quiet.deliver("P1");
    await settle();
    assert.deepEqual(quiet.said,[]);
  }
  const own=lab({followed:id});
  own.deliver("P1");
  await settle();
  assert.equal(own.said.length,1);
  assert.match(own.said[0].text,/^New job: Food bag to .+\. The planner chose me\. /);
  for(let n=0;n<240*60&&!own.rows.some(row=>row.event==="delivered");n++){
    own.drone.tick(1/60);
    if(own.drone.scanning)own.drone.observe(new Uint8ClampedArray(160*96*4),160,96);
  }
  await settle();
  assert.ok(own.said.every(line=>line.by===id));
  assert.match(own.said.at(-1).text,/^Delivered: Food bag to .+, .+ after it was ordered\.$/);
});

test("a rover answers for itself, refuses orders it cannot take and is not moved by them",async()=>{
  const site=lab().pickup,machine=rover("R1",{x:site.x+1,z:site.z+1}),s=lab({followed:"R1",extra:[machine]});
  assert.equal((await s.hear("what are you doing?")).said[0].text,"I'm at my dock, waiting for a delivery.");
  const {said,rows}=await s.hear("head to the parcel");
  assert.equal(said[0].by,"R1");
  assert.equal(said[0].kind,"rover");
  assert.match(said[0].text,/^I only take deliveries the planner gives me/);
  assert.deepEqual(moved(rows),[]);
  s.deliver("P1",{tier:"standard"});
  await settle();
  assert.match(s.said.at(-1).text,/^New job: /);
  assert.match((await s.hear("rover 1, where are you going?")).said[0].text,/^I'm on my way to .+ to collect a parcel for /);
  machine.told.pickup();
  assert.match((await s.hear("deliver it")).said[0].text,/^I'm already taking my parcel to /);
  for(const text of ["stop","hold on"])assert.equal((await s.hear(text)).said[0].text,"We're holding because you asked. This stops the drones only.");
});

test("a voice that fails never stops an order or the flight",async()=>{
  const s=lab({failing:true});
  await s.hear("D3, head to the parcel");
  await s.hear("D4 come home");
  s.deliver("P1");
  await settle();
  assert.ok(s.drone.errands.some(one=>one.index===2)&&s.drone.errands.some(one=>one.index===3));
  const before=s.drone.poses.map(({x,z})=>[x,z]);
  for(let n=0;n<240;n++)s.drone.tick(1/60);
  assert.notDeepEqual(s.drone.poses.map(({x,z})=>[x,z]),before);
});

test("numbers, units and ids are said in words, and place names are left alone",()=>{
  assert.equal(natural("R1 needs less energy: 2\u00a0Wh against 4.8\u00a0Wh"),"Rover 1 needs less energy: 2 watt hours against 4.8 watt hours");
  assert.equal(natural("D3 in 1 min 1 s, D4 at 20%"),"Drone 3 in 1 minute 1 second, Drone 4 at 20 percent");
  assert.equal(natural("D4 Diner"),"D4 Diner");
  assert.equal(causeWords({how:"battery",label:"",charge:23,charger:"C1",decided:null}),"My battery was at 23 percent when the planner sent me to charge.");
  assert.equal(changeWords({event:"charge",drone:1,charge:23,charger:"C1",queued:false},null),"I'm going to charge at C1. My battery is at 23 percent.");
  assert.equal(changeWords({event:"released",drone:1,command:"Pizza to Mill",reason:"had to charge"},null),"I gave my job back: Pizza to Mill. Reason: had to charge.");
  assert.equal(changeWords({event:"scan",drone:1},null),null);
});
