import test from "node:test";
import assert from "node:assert/strict";
import * as flight from "../../scripts/flight.js";
import * as energyModel from "../../scripts/energy.js";
import * as LW from "../../scripts/living_world.js";
import {parcelKinds,hoverOver} from "../../scripts/delivery.js";
import {chicago,bayAt1942} from "./rest_groups.mjs";

const {createEnergy,policy}=energyModel;
const {airspace,packagesFor,createFleet}=flight;
const frame=1/60;
const called=[1,3,5];

function calledBack(looks,{seconds,onSetDown=null}){
  const site=chicago(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=bayAt1942.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const probe=createEnergy(space,poses.length,{});
  const energy=createEnergy(space,poses.length,{levels:poses.map((pose,i)=>called.includes(i)?probe.returnCost(pose,{payload:0})+policy.reserve:90)});
  let ticks=0,n=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,t:n*frame}),()=>{},{energy,timer:()=>ticks+=12/looks,sliceMs:12});
  bayAt1942.forEach(({to},i)=>{if(!called.includes(i))assert.equal(fleet.sendTo([i],to[0],to[2],"T"+(i+1)),null);});
  const onGround=i=>poses[i].y-space.height(poses[i].x,poses[i].z)<=.05;
  const lifts=poses.map(()=>[]),touches=poses.map(()=>[]),charging=poses.map(()=>null),spentOnGround=[],emptyInAir=[],inside=new Set();
  let was=poses.map((_,i)=>onGround(i)),heard=false;
  for(;n<seconds*60;n++){
    const before=poses.map((p,i)=>({x:p.x,y:p.y,z:p.z,charge:energy.charge(i)}));
    fleet.tick(frame);
    const states=energy.snapshot(poses).drones;
    poses.forEach((p,i)=>{
      const down=onGround(i),still=p.x===before[i].x&&p.y===before[i].y&&p.z===before[i].z;
      if(was[i]&&!down)lifts[i].push(n*frame);
      if(!was[i]&&down)touches[i].push(n*frame);
      was[i]=down;
      if(down&&still&&energy.charge(i)<before[i].charge&&!spentOnGround.some(line=>line.startsWith("D"+(i+1)+" ")))spentOnGround.push("D"+(i+1)+" spent charge standing on the ground at "+(n*frame).toFixed(1)+" s, "+states[i]);
      if(!down&&!(energy.charge(i)>0)&&!emptyInAir.includes("D"+(i+1)))emptyInAir.push("D"+(i+1));
      if(states[i]==="charging")charging[i]??=n*frame;
      for(let k=i+1;k<poses.length;k++){
        const q=poses[k];
        if((!down||!onGround(k))&&Math.abs(p.y-q.y)<1&&Math.hypot(p.x-q.x,p.z-q.z)<1.2)inside.add("D"+(i+1)+" and D"+(k+1));
      }
    });
    if(onSetDown&&!heard&&rows.some(row=>row.event==="setDown"&&row.drone===onSetDown.drone)){heard=true;assert.equal(fleet.send(onSetDown.command),null);}
  }
  const downs=poses.map((_,i)=>rows.filter(row=>row.event==="setDown"&&row.drone===i+1).map(row=>row.t));
  return {rows,energy,poses,downs,lifts,touches,charging,spentOnGround,emptyInAir,inside:[...inside]};
}

for(const looks of [1,2,6]){
  test("Chicago seed 3 at 1942 s, D2, D4 and D6 called back together, "+looks+" look"+(looks>1?"s":"")+" a frame: a drone that has lifted off from a set-down on its way to its charger does not set down again before it gets there",()=>{
    const run=calledBack(looks,{seconds:300});
    const again=called.flatMap(i=>run.downs[i].filter(t=>run.lifts[i].some(lift=>lift<t&&run.downs[i].some(down=>down<lift))).map(t=>"D"+(i+1)+" set down again at "+t.toFixed(1)+" s, after lifting off from a set-down at "+run.lifts[i].filter(lift=>lift<t).at(-1).toFixed(1)+" s"));
    assert.deepEqual(again,[]);
    assert.deepEqual(run.emptyInAir,[]);
    assert.deepEqual(run.inside,[],"drones in the air closer than 1.2 units across and 1 unit in height");
    const states=run.energy.snapshot(run.poses).drones;
    assert.deepEqual(called.filter(i=>run.charging[i]===null&&states[i]!=="queued").map(i=>"D"+(i+1)+" "+states[i]),[],"never reached its charger or its queue");
  });

  test("Chicago seed 3 at 1942 s, "+looks+" look"+(looks>1?"s":"")+" a frame: D2, queued, is given D6's bay while it sets down because D6 is sent back to survey; each drone whose charger changed on its way down goes to its new charger once it has landed, and none spends charge standing on the ground",()=>{
    const run=calledBack(looks,{seconds:300,onSetDown:{drone:2,command:"D6 back to survey"}});
    const changed=called.filter(i=>run.rows.some(row=>row.drone===i+1&&(row.event==="bay"||row.event==="charge")&&row.t>(run.downs[i][0]??Infinity)&&row.t<(run.touches[i].find(t=>t>run.downs[i][0])??Infinity)));
    assert.ok(changed.includes(1),"D2 was not given a bay while it set down");
    assert.deepEqual(changed.filter(i=>run.charging[i]===null).map(i=>"D"+(i+1)+" never charged: it stands at "+[run.poses[i].x,run.poses[i].y,run.poses[i].z].map(v=>v.toFixed(2)).join(",")+" with "+run.energy.charge(i).toFixed(2)+"%"),[]);
    assert.deepEqual(run.spentOnGround,[]);
    assert.deepEqual(run.emptyInAir,[]);
  });
}

function carrierBesideDrop(lastCall){
  const site=chicago(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const group=[3,1,0,4,5,2].map(k=>bayAt1942[k]),poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const energy=createEnergy(space,poses.length,{levels:poses.map((_,i)=>i===0?45:90)});
  let calls=false,held=false,ticks=0,n=0;
  const quiet={leave:[],moves:[],back:[],checked:false};
  const lateCalls=Object.create(energy,{due:{value:(...args)=>calls?energy.due(...args):quiet}});
  const fleet=createFleet(space,poses,row=>rows.push({...row,t:n*frame}),()=>{},{energy:lateCalls,timer:()=>ticks+=held?1e9:2,sliceMs:12,settleEffort:()=>held?{each:0,all:0}:flight.SETTLE_EFFORT});
  const from=site.points.find(point=>point.name==="Jimmy John's"),to=site.points.find(point=>point.name==="Gateway Center IV"),parcel=parcelKinds[0];
  const drop=hoverOver(space,to.set),beside=[[drop.x+.4,drop.z],[drop.x,drop.z+.4]],bay=site.chargers.find(charger=>charger.id==="C14").bays[0];
  [[2,0],[3,4],[4,5]].forEach(([i,k])=>assert.equal(fleet.sendTo([i],bayAt1942[k].to[0],bayAt1942[k].to[2],"T"+(i+1)),null));
  assert.equal(fleet.sendTo([1],...beside[0],"beside the drop"),null);
  assert.equal(fleet.deliver({id:"S1",kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600}),null);
  assert.equal(rows.find(row=>row.event==="dispatch"&&row.id==="S1")?.drone,1,"D1 was not sent for the parcel");
  const onGround=()=>poses[0].y-space.height(poses[0].x,poses[0].z)<=.05;
  const carrying=()=>fleet.errands.some(errand=>errand.index===0&&errand.id==="S1"&&errand.carrying);
  const wayCost=()=>energy.pathCost({x:poses[0].x,y:space.height(poses[0].x,poses[0].z),z:poses[0].z},[{x:bay.x,y:bay.y,z:bay.z}],{payload:parcel.kg});
  const lifts=[],emptyInAir=[];
  let was=onGround(),crowding=true,nearestToDrop=Infinity;
  const run=(seconds,done=()=>false)=>{
    for(const last=n+seconds*60;n<last&&!done();n++){
      if(crowding&&n%180===0)assert.equal(fleet.sendTo([1],...beside[(n/180)%2],"beside the drop"),null);
      fleet.tick(frame);
      const down=onGround();
      if(was&&!down)lifts.push(n*frame);
      was=down;
      if(!down&&!(energy.charge(0)>0)&&!emptyInAir.length)emptyInAir.push("D1 at 0% in the air at "+(n*frame).toFixed(1)+" s");
      if(carrying())nearestToDrop=Math.min(nearestToDrop,Math.hypot(poses[0].x-drop.x,poses[0].y-drop.y,poses[0].z-drop.z));
      if(lastCall&&!calls&&energy.charge(0)<wayCost()){calls=true;held=true;}
    }
  };
  const settled=lastCall?()=>rows.some(row=>row.event==="staysDown"&&row.drone===1):()=>rows.some(row=>row.event==="empty"&&row.drone===1)&&onGround();
  run(1500,settled);
  assert.ok(settled(),lastCall?"D1 never stayed down for lack of charge":"D1 did not run out and come down");
  assert.ok(carrying(),"D1 has no parcel aboard");
  assert.ok(nearestToDrop>1,"D1 reached the drop, so it never waited at a stand");
  const down=n*frame,charge=energy.charge(0);
  held=false;crowding=false;
  assert.equal(fleet.sendTo([1],space.home.x,space.home.z,"home"),null);
  run(300);
  return {lifts:lifts.filter(t=>t>=down).map(t=>"D1 left the ground at "+t.toFixed(1)+" s, "+(t-down).toFixed(1)+" s after its drop was freed, with "+charge.toFixed(2)+"%"),carrying:carrying(),emptyInAir:lastCall?emptyInAir:[]};
}

for(const [lastCall,how] of [[true,"is called back to charge only when its charge is below the way from the ground to its charger, sets down and stays down for lack of charge"],[false,"is never called back, runs out of charge there and comes down"]]){
  test("Chicago seed 3: D1 carries a parcel to Gateway Center IV and waits at a stand beside the drop while D2 is pinned over it; it "+how+"; once D2 leaves the drop, D1 stays on the ground with its parcel",()=>{
    const run=carrierBesideDrop(lastCall);
    assert.deepEqual(run.lifts,[]);
    assert.deepEqual(run.emptyInAir,[]);
    assert.ok(run.carrying,"the parcel did not stay with D1");
  });
}
