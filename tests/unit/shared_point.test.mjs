import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {citySite} from "../../scripts/city_layer.js";
import {airspace,packagesFor,createFleet,flownPath} from "../../scripts/flight.js";
import {placeChargers,createEnergy} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds,hoverOver} from "../../scripts/delivery.js";
import * as LW from "../../scripts/living_world.js";

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const calm={temperature:15,windSpeed:1,windGust:2,windToward:[1,0]};
const frame=1/60;
const across=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);

function chicago(){
  const layer=JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url))));
  const site=placeDeliveryPoints(placeChargers(citySite(layer,{manifest,label:"Chicago",seed:2})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const point=name=>site.points.find(p=>p.name===name);
  return {site,space,point};
}

function beside(space,shop,turn=0){
  const over=hoverOver(space,shop.set);
  for(const reach of [6,7,8,9,10])for(let k=0;k<16;k++){
    const x=over.x+reach*Math.cos((k+turn)*Math.PI/8),z=over.z+reach*Math.sin((k+turn)*Math.PI/8),y=Math.max(over.y,space.height(x,z)+1);
    const path=space.safe(x,y,z)?flownPath(space,{x,y,z},over):null;
    if(path&&Math.max(...path.map(p=>p.y))<=y+1)return {x,y,z,yaw:0};
  }
  throw new Error("no place beside "+shop.name);
}

function fleetOf(space,poses){
  const rows=[],books=[],trips=[];
  const fleet=createFleet(space,poses,row=>rows.push({t:fleet?.clock??0,...row}),()=>{},{energy:createEnergy(space,poses.length,{}),air:()=>calm,ledger:{record:book=>books.push({...book,t:fleet.clock})}});
  fleet.onTrip(trip=>trips.push(trip));
  return {fleet,rows,books,trips,poses};
}

function order(id,from,to){
  const parcel=parcelKinds[0];
  return {id,kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600};
}

function runUntil(run,seconds,done,each=()=>{}){
  for(let n=0;n<seconds*60;n++){
    if(done())return true;
    run.fleet.tick(frame);
    each();
  }
  return done();
}

function separationWatch(poses){
  const inside=[];
  return {inside,check(t){
    for(let i=0;i<poses.length;i++)for(let k=i+1;k<poses.length;k++){
      const a=poses[i],b=poses[k];
      if(Math.abs(a.y-b.y)<1&&across(a,b)<1.2)inside.push("D"+(i+1)+" and D"+(k+1)+" at "+t.toFixed(2)+" s");
    }
  }};
}

const busy=(run,i)=>run.fleet.errands.some(errand=>errand.index===i);
const bookOf=(run,type,id)=>run.books.find(book=>book.type===type&&book.id===id);
const dispatchOf=(run,id)=>run.rows.find(row=>row.event==="dispatch"&&row.id===id);

function twoOrders(space,point,{near,one,two,booked},{first,second}){
  const shop=point(near),far=hoverOver(space,point("The UPS Store").set);
  const run=fleetOf(space,[{...far,yaw:0},beside(space,shop)]),watch=separationWatch(run.poses),each=()=>watch.check(run.fleet.clock);
  assert.equal(run.fleet.sendTo([1],run.poses[1].x,run.poses[1].z,"beside the shop"),null);
  if(first){
    run.fleet.deliver(order("A1",point(one[0]),point(one[1])));
    assert.equal(dispatchOf(run,"A1")?.drone,1,"the far drone was not the one sent first");
  }
  assert.ok(runUntil(run,60,()=>!busy(run,1),each),"the near drone never finished its errand");
  const sentAt=run.fleet.clock;
  if(second){
    run.fleet.deliver(order("A2",point(two[0]),point(two[1])));
    assert.equal(dispatchOf(run,"A2")?.drone,2,"the near drone was not the one sent second");
  }
  const wanted=[first&&"A1",second&&"A2"].filter(Boolean);
  assert.ok(runUntil(run,600,()=>wanted.every(id=>bookOf(run,booked,id)),each),"the parcels were not "+booked);
  const at=(type,id)=>bookOf(run,type,id)?.t,taken=id=>run.trips.find(trip=>trip.job.id===id)?.legs.at(-1).waits.pointTaken;
  return {far:at(booked,"A1"),near:at(booked,"A2"),farPickup:at("pickup","A1"),nearPickup:at("pickup","A2"),farTaken:taken("A1"),nearTaken:taken("A2"),sentAt,inside:watch.inside};
}

const service=3,replan=3;

test("of two drones sent to one pickup, the one sent second that can be there first collects first, and the first one waits only for that",()=>{
  const {space,point}=chicago();
  const errands={near:"BenjYehuda",one:["BenjYehuda","Art Institute Dormitory"],two:["BenjYehuda","The UPS Store"],booked:"pickup"};
  const both=twoOrders(space,point,errands,{first:true,second:true});
  const farAlone=twoOrders(space,point,errands,{first:true,second:false}),nearAlone=twoOrders(space,point,errands,{first:false,second:true});
  assert.ok(both.near<both.far,"the near drone, sent at "+both.sentAt.toFixed(1)+" s, collected at "+both.near.toFixed(1)+" s, after the far drone at "+both.far.toFixed(1)+" s");
  assert.ok(both.near-both.sentAt<=nearAlone.near-nearAlone.sentAt+replan,"the near drone took "+(both.near-both.sentAt).toFixed(1)+" s to collect, "+(nearAlone.near-nearAlone.sentAt).toFixed(1)+" s when it flies alone");
  assert.ok(both.far<=farAlone.far+service+replan,"the far drone collected at "+both.far.toFixed(1)+" s, "+farAlone.far.toFixed(1)+" s when it flies alone");
  assert.deepEqual(both.inside,[]);
});

test("a loaded drone due later at a drop gives the drop to one that collected after it and is due there first",()=>{
  const {space,point}=chicago();
  const errands={near:"BenjYehuda",one:["Jersey Mike's Subs","Gateway Center IV"],two:["BenjYehuda","Gateway Center IV"],booked:"delivered"};
  const both=twoOrders(space,point,errands,{first:true,second:true});
  const farAlone=twoOrders(space,point,errands,{first:true,second:false}),nearAlone=twoOrders(space,point,errands,{first:false,second:true});
  assert.ok(both.nearPickup<both.farPickup,"the drone sent second did not collect first");
  assert.ok(both.far<both.near,"D1, collected at "+both.farPickup.toFixed(1)+" s, delivered at "+both.far.toFixed(1)+" s, after D2 at "+both.near.toFixed(1)+" s; alone they deliver at "+farAlone.far.toFixed(1)+" s and "+(nearAlone.near-nearAlone.sentAt+both.sentAt).toFixed(1)+" s");
  assert.equal(both.farTaken,0,"D1 stood "+both.farTaken+" s for the drop");
  assert.ok(both.nearTaken<=service+replan,"D2 stood "+both.nearTaken.toFixed(1)+" s for the drop D1 serves in "+service+" s");
  assert.deepEqual(both.inside,[]);
});

test("drones waiting beside one drop go to it in the order they were due there, not in the order their errands were given",()=>{
  const {space,point}=chicago();
  const drop=point("Art Institute Dormitory"),far=hoverOver(space,point("The UPS Store").set);
  const run=fleetOf(space,[{...far,yaw:0},beside(space,point("BenjYehuda")),beside(space,point("BenjYehuda"),8)]),watch=separationWatch(run.poses);
  const each=()=>watch.check(run.fleet.clock);
  for(const i of [1,2])assert.equal(run.fleet.sendTo([i],run.poses[i].x,run.poses[i].z,"beside its shop"),null);
  run.fleet.deliver(order("B1",point("Jersey Mike's Subs"),drop));
  assert.equal(dispatchOf(run,"B1")?.drone,1,"D1 was not sent first");
  assert.ok(runUntil(run,60,()=>!busy(run,1)&&!busy(run,2),each),"the other drones never finished their errands");
  run.fleet.deliver(order("B2",point("BenjYehuda"),drop));
  assert.equal(dispatchOf(run,"B2")?.drone,2,"D2 was not sent second");
  assert.ok(runUntil(run,300,()=>bookOf(run,"pickup","B1"),each),"D1 never collected");
  run.fleet.deliver(order("B3",point("Jimmy John's"),drop));
  assert.equal(dispatchOf(run,"B3")?.drone,3,"D3 was not sent third");
  assert.ok(runUntil(run,600,()=>["B1","B2","B3"].every(id=>bookOf(run,"delivered",id)),each),"the three parcels were not all delivered");
  const at=id=>bookOf(run,"delivered",id).t,collected=id=>bookOf(run,"pickup",id).t;
  assert.ok(collected("B2")<collected("B1")&&collected("B1")<collected("B3"),"the parcels were collected in another order than B2, B1, B3");
  assert.ok(at("B2")<at("B1")&&at("B2")<at("B3"),"D2, first at the drop, did not deliver first");
  assert.ok(at("B1")<at("B3"),"D1, waiting at the drop since "+collected("B1").toFixed(1)+" s, delivered at "+at("B1").toFixed(1)+" s, after D3 which collected at "+collected("B3").toFixed(1)+" s and delivered at "+at("B3").toFixed(1)+" s");
  assert.deepEqual(watch.inside,[]);
});

test("a drone that waited its turn at a pickup holds the drop by when it can be there, not by its place in the pickup's line",()=>{
  const {space,point}=chicago();
  const drop=point("Gateway Center IV"),far=hoverOver(space,point("The UPS Store").set);
  const run=fleetOf(space,[{...far,yaw:0},beside(space,point("BenjYehuda")),beside(space,point("Jersey Mike's Subs"))]),watch=separationWatch(run.poses);
  const each=()=>watch.check(run.fleet.clock),taken=id=>run.trips.find(trip=>trip.job.id===id)?.legs.map(leg=>leg.waits.pointTaken);
  for(const i of [1,2])assert.equal(run.fleet.sendTo([i],run.poses[i].x,run.poses[i].z,"beside its shop"),null);
  run.fleet.deliver(order("C1",point("BenjYehuda"),drop));
  assert.equal(dispatchOf(run,"C1")?.drone,1,"D1 was not sent first");
  assert.ok(runUntil(run,60,()=>!busy(run,1)&&!busy(run,2),each),"the other drones never finished their errands");
  run.fleet.deliver(order("C2",point("BenjYehuda"),point("The UPS Store")));
  assert.equal(dispatchOf(run,"C2")?.drone,2,"D2 was not sent second");
  assert.ok(runUntil(run,300,()=>bookOf(run,"pickup","C1"),each),"D1 never collected");
  run.fleet.deliver(order("C3",point("Jersey Mike's Subs"),drop));
  assert.equal(dispatchOf(run,"C3")?.drone,3,"D3 was not sent third");
  assert.ok(runUntil(run,600,()=>["C1","C3"].every(id=>run.trips.some(trip=>trip.job.id===id)),each),"the two parcels for the drop were not delivered");
  const at=id=>bookOf(run,"delivered",id).t;
  assert.ok(at("C3")<at("C1"),"D3, collected at "+bookOf(run,"pickup","C3").t.toFixed(1)+" s, delivered at "+at("C3").toFixed(1)+" s, after D1 at "+at("C1").toFixed(1)+" s");
  assert.ok(bookOf(run,"pickup","C2").t<bookOf(run,"pickup","C1").t,"D1 did not wait for D2 at the pickup");
  assert.equal(taken("C3").at(-1),0,"D3 stood "+taken("C3").at(-1)+" s for the drop");
  assert.deepEqual(watch.inside,[]);
});
