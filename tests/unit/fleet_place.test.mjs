import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {expedition,airspace,packagesFor,createFleet} from "../../scripts/flight.js";
import {placeChargers} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds} from "../../scripts/delivery.js";
import {describeEvent} from "../../scripts/lab_controls.js";
import * as LW from "../../scripts/living_world.js";

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const frame=1/60,parcel=parcelKinds[0];
const apart=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);

function campShop(){
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const shop=site.points.find(point=>point.role==="pickup"),drops=site.points.filter(point=>point.role==="drop");
  return {space,shop,drops};
}

function hoverAt(space,{x,z},reach,side){
  for(let k=0;k<24;k++){
    const angle=side+k*Math.PI/12,px=x+reach*Math.cos(angle),pz=z+reach*Math.sin(angle),py=space.height(px,pz)+3;
    if(space.safe(px,py,pz))return {x:px,y:py,z:pz,yaw:0};
  }
  return null;
}

function hoverNear(space,shop,reaches,side){
  for(const reach of reaches){
    const spot=hoverAt(space,shop,reach,side);
    if(spot)return spot;
  }
  throw Error("no safe hover "+reaches.join(" or ")+" m from the shop");
}

function shareShop(holderReaches){
  const {space,shop,drops}=campShop();
  const waiter=hoverNear(space,shop.set,[4],0),holder=hoverNear(space,shop.set,holderReaches,Math.PI);
  const poses=[waiter,holder],rows=[],lines=[],holderMetres=apart(holder,shop.set);
  const fleet=createFleet(space,poses,row=>rows.push(row),(title,detail)=>lines.push({t:fleet.clock,title,detail}),{});
  const run=(until,limit)=>{for(let n=0;n<limit*60&&!until();n++){fleet.tick(frame);fleet.status();}};
  assert.equal(fleet.sendTo([0],waiter.x,waiter.z,"hold"),null);
  run(()=>rows.some(row=>row.event==="arrived"&&row.drone===1),30);
  run(()=>false,5);
  assert.equal(fleet.deliver({id:"P1",kind:"deliver",from:shop,to:drops[0],parcel,payload:parcel.kg,due:3600,placed:"auto"}),null);
  assert.equal(fleet.errands.find(errand=>errand.id==="P1")?.index,1,"the first order did not go to D2, the only free drone");
  run(()=>!fleet.errands.some(errand=>errand.index===0),30);
  assert.equal(fleet.deliver({id:"P2",kind:"deliver",from:shop,to:drops[1%drops.length],parcel,payload:parcel.kg,due:3600,placed:"auto"}),null);
  assert.equal(fleet.errands.find(errand=>errand.id==="P2")?.index,0,"the second order did not go to D1");
  const placed=fleet.clock;
  run(()=>rows.filter(row=>row.event==="pickup").length===2,300);
  const pickups=rows.filter(row=>row.event==="pickup").map(row=>row.drone);
  return {shop,rows,lines,pickups,placed,holderMetres};
}

test("a drone given a pickup that another drone holds goes first when it can collect and be gone before the holder arrives, the place stays given, and a log row says who went first, at which place, and who waits",()=>{
  const {shop,rows,pickups,holderMetres}=shareShop([150,120,100,80,60]);
  assert.deepEqual(pickups,[1,2],"the order of collection at "+shop.name+", the holder starting "+holderMetres.toFixed(1)+" m away");
  const ahead=rows.filter(row=>row.event==="ahead");
  assert.deepEqual(ahead.map(({drone,place,waiting})=>({drone,place,waiting})),[{drone:1,place:shop.name,waiting:2}]);
  assert.equal(describeEvent(ahead[0]),"D1 goes first at "+shop.name+" · D2 waits until it has gone");
});

test("a drone that waits beside a pickup the holder reaches first says so on its line, without a time, and its normal line comes back once the holder has gone",()=>{
  const {shop,rows,lines,pickups,placed}=shareShop([8]);
  assert.deepEqual(pickups,[2,1],"the order of collection at "+shop.name);
  assert.deepEqual(rows.filter(row=>row.event==="ahead"),[]);
  const holderDone=rows.find(row=>row.event==="pickup"&&row.drone===2).t??Infinity;
  const ownLines=lines.filter(line=>line.t>=placed&&line.detail.startsWith("D1"));
  const waits=ownLines.filter(line=>line.detail.startsWith("D1 waits beside the pickup: D2 is collecting there first · "));
  assert.ok(waits.length>0,"D1's line while it waited: "+JSON.stringify([...new Set(ownLines.map(line=>line.detail))].slice(0,4)));
  assert.ok(waits.every(line=>!/\d+\s*s\b/.test(line.detail)),"a wait line names a time");
  const after=ownLines.filter(line=>line.t>waits.at(-1).t);
  assert.ok(after.length>0&&after.every(line=>line.detail.startsWith("D1 · ")),"D1's line after D2 had gone: "+JSON.stringify([...new Set(after.map(line=>line.detail))].slice(0,3))+" (D2 collected at "+holderDone+")");
});

function kiosk(space,drop,reaches,name){
  const {x,y,z}=hoverNear(space,drop.set,reaches,0);
  return {role:"pickup",name,set:{x,y:space.height(x,z),z}};
}

function shareDrop(){
  const {space,drops}=campShop(),drop=drops[0];
  const far=kiosk(space,drop,[150,120,100,80,60],"Far kiosk"),near=kiosk(space,drop,[6],"Near kiosk");
  const poses=[hoverNear(space,near.set,[4],0),hoverNear(space,far.set,[4],0)],rows=[];
  const fleet=createFleet(space,poses,row=>rows.push(row),()=>{},{});
  const run=(until,limit)=>{for(let n=0;n<limit*60&&!until();n++)fleet.tick(frame);};
  assert.equal(fleet.sendTo([0],poses[0].x,poses[0].z,"hold"),null);
  run(()=>rows.some(row=>row.event==="arrived"&&row.drone===1),30);
  run(()=>false,5);
  assert.equal(fleet.deliver({id:"P1",kind:"deliver",from:far,to:drop,parcel,payload:parcel.kg,due:3600,placed:"auto"}),null);
  assert.equal(fleet.errands.find(errand=>errand.id==="P1")?.index,1,"the first order did not go to D2, the only free drone");
  run(()=>!fleet.errands.some(errand=>errand.index===0),30);
  assert.equal(fleet.deliver({id:"P2",kind:"deliver",from:near,to:drop,parcel,payload:parcel.kg,due:3600,placed:"auto"}),null);
  assert.equal(fleet.errands.find(errand=>errand.id==="P2")?.index,0,"the second order did not go to D1");
  run(()=>rows.filter(row=>row.event==="delivered").length===2,300);
  const pickups=rows.filter(row=>row.event==="pickup").map(row=>row.drone),delivered=rows.filter(row=>row.event==="delivered").map(row=>row.drone);
  return {drop,rows,pickups,delivered,metres:{far:apart(far.set,drop.set),near:apart(near.set,drop.set)}};
}

test("a carrier whose drop-off another carrier holds sets down first when it can be done and gone before the holder arrives, and a log row says who went first, at which drop-off, and who waits",()=>{
  const {drop,rows,pickups,delivered,metres}=shareDrop();
  assert.deepEqual(pickups,[2,1],"D2 did not collect first, so it does not hold "+drop.name);
  assert.deepEqual(delivered,[1,2],"the order of setting down at "+drop.name+", the holder collecting "+metres.far.toFixed(1)+" m from it, the other "+metres.near.toFixed(1)+" m");
  const ahead=rows.filter(row=>row.event==="ahead");
  assert.deepEqual(ahead.map(({drone,place,waiting})=>({drone,place,waiting})),[{drone:1,place:drop.name,waiting:2}]);
});
