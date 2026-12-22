import test from "node:test";
import assert from "node:assert/strict";
import {airspace,packagesFor,createFleet,SETTLE_EFFORT} from "../../scripts/flight.js";
import {createEnergy,policy} from "../../scripts/energy.js";
import {createTalk} from "../../scripts/vehicle_talk.js";
import {plainCommand} from "../../scripts/plain_command.js";
import * as LW from "../../scripts/living_world.js";
import {trappedGroup,tokyo,chicago,bayAt439} from "./rest_groups.mjs";

const frame=1/60;

function flown(site,group,{levels,sendsRest=false,bodies=()=>[],effort=()=>SETTLE_EFFORT,look=()=>2,followed}){
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[],said=[];
  const probe=createEnergy(space,group.length,{}),energy=createEnergy(space,group.length,{levels:levels(probe,poses,space)});
  let ticks=0,handle=null;
  const talk=createTalk({fleet:()=>handle,followed:()=>followed,watching:()=>true,decisions:{find:()=>null,entry:()=>null},say:line=>said.push(line.text),later:run=>run()});
  const fleet=createFleet(space,poses,row=>{rows.push(row);talk.record(row);},()=>{},{energy,bodies,timer:()=>ticks+=look(),sliceMs:12,settleEffort:effort});
  handle={get vehicles(){return fleet.vehicles;},get errands(){return fleet.errands;},get stopped(){return fleet.stopped;},get energy(){return energy.snapshot(poses);},core:{packages:[]},poses,ledger:null,send:fleet.send,sendTo:fleet.sendTo,status:fleet.status};
  if(sendsRest)group.forEach(({to},i)=>{if(to&&"D"+(i+1)!==followed)assert.equal(fleet.sendTo([i],to[0],to[1],"T"+(i+1)),null);});
  const index=Number(followed.slice(1))-1;
  const aloft=()=>poses[index].y-space.height(poses[index].x,poses[index].z)>.05;
  const run=(seconds,done=()=>false)=>{for(let n=0;n<seconds*60&&!done();n++)fleet.tick(frame);return done();};
  const ask=text=>{said.length=0;talk.follow(plainCommand(text));return said.at(-1);};
  const logged=event=>rows.some(row=>row.event===event&&row.drone===index+1);
  return {fleet,energy,poses,rows,said,run,aloft,ask,logged};
}

const waiting=(changes={})=>{
  const scene={held:true};
  return Object.assign(scene,flown(tokyo(2),trappedGroup,{followed:"D5",sendsRest:true,
    levels:(probe,poses,space)=>poses.map(({x,z},i)=>i===4?probe.returnCost({x,y:space.height(x,z)+.02,z},{payload:0})+policy.reserve+1.5:90),
    look:()=>scene.held?1e9:2,effort:()=>scene.held?{each:1,all:1}:SETTLE_EFFORT,...changes}));
};
const CLAIMS_GROUND=/I've set down|on the ground\.|I'm on the ground|staying on the ground/;

test("a drone coming down to save its battery says so on the way, says it is down once it is, and stops saying it when it lifts off",()=>{
  const s=waiting();
  assert.ok(s.run(600,()=>s.logged("setDown")));
  const own=s.said.at(-1);
  assert.equal(s.aloft(),true);
  assert.doesNotMatch(own,CLAIMS_GROUND);
  assert.match(own,/^I'm setting down/);
  s.run(2);
  assert.equal(s.aloft(),true);
  assert.match(s.ask("what are you doing?"),/^I'm setting down on the ground to save my battery/);
  assert.match(s.ask("why?"),/^I'm setting down/);
  assert.ok(s.run(300,()=>!s.aloft()));
  s.run(20);
  assert.match(s.ask("what are you doing?"),/^I've set down on the ground to save my battery/);
  assert.match(s.ask("where are you?"),/^I've set down/);
  assert.match(s.ask("D5, keep going"),/^I can't carry on yet\. I've set down/);
  s.held=false;
  assert.ok(s.run(300,()=>s.aloft()));
  s.run(1);
  assert.match(s.ask("what are you doing?"),/^I'm going to a charger/);
});

test("a drone with somebody below every clear place says it is waiting in the air, not that it is down",()=>{
  const s=waiting({bodies:(x,z)=>[{x,z}]});
  s.run(50);
  assert.equal(s.aloft(),true);
  assert.equal(s.logged("setDown"),false);
  assert.equal(s.ask("what are you doing?"),"I'm waiting in the air to set down: somebody is standing below.");
});

test("a drone that lands without the charge to leave says it is staying there, and no longer that its way may clear",()=>{
  const s=flown(chicago(3),bayAt439,{followed:"D3",look:()=>2,effort:()=>({each:0,all:0}),levels:(probe,poses)=>poses.map((pose,i)=>i===2?probe.returnCost(pose,{payload:0})/2:90)});
  assert.ok(s.run(200,()=>s.logged("staysDown")));
  s.run(5);
  assert.equal(s.aloft(),false);
  assert.match(s.ask("what are you doing?"),/^I'm staying on the ground\. I have not enough charge to reach a charger/);
  s.fleet.stop();
  assert.match(s.ask("what are you doing?"),/^I'm staying on the ground/);
});

test("a drone that runs out in the air says it is coming down until it has, then that it is on the ground",()=>{
  const s=flown(chicago(3),bayAt439,{followed:"D1",levels:(probe,poses)=>poses.map((_,i)=>i===0?.5:90)});
  assert.ok(s.run(90,()=>s.logged("empty")));
  const own=s.said.at(-1);
  assert.equal(s.aloft(),true);
  assert.doesNotMatch(own,CLAIMS_GROUND);
  assert.equal(own,"I've run out of charge, and I'm coming down where I am.");
  s.run(.5);
  assert.equal(s.aloft(),true);
  assert.equal(s.ask("what are you doing?"),"I've run out of charge, and I'm coming down where I am.");
  assert.ok(s.run(90,()=>!s.aloft()));
  s.run(1);
  assert.equal(s.ask("what are you doing?"),"I'm on the ground. I ran out of charge.");
});
