import test from "node:test";
import assert from "node:assert/strict";
import * as flight from "../../scripts/flight.js";
import * as energyModel from "../../scripts/energy.js";
import * as LW from "../../scripts/living_world.js";
import {parcelKinds,hoverOver} from "../../scripts/delivery.js";
import {chicago,bayAt1942} from "./rest_groups.mjs";

const {createEnergy}=energyModel;
const {airspace,packagesFor,createFleet}=flight;
const frame=1/60;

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
