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
const settle=2;
const across=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);

function chicago(){
  const layer=JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url))));
  const site=placeDeliveryPoints(placeChargers(citySite(layer,{manifest,label:"Chicago",seed:2})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const point=name=>site.points.find(p=>p.name===name);
  return {space,point};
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

function order(id,from,to){
  const parcel=parcelKinds[0];
  return {id,kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600};
}

function watchBeside(run,drop){
  const restedAt=new Map(),stillSince=new Map(),inside=[],last=run.poses.map(p=>({...p}));
  return {restedAt,inside,check(){
    const t=run.fleet.clock,loaded=new Set(run.fleet.errands.filter(errand=>errand.carrying).map(errand=>errand.index));
    run.poses.forEach((p,i)=>{
      const still=p.x===last[i].x&&p.y===last[i].y&&p.z===last[i].z,off=across(p,drop);
      if(!still||!loaded.has(i)||off<=1||off>=10)stillSince.delete(i);
      else if(!stillSince.has(i))stillSince.set(i,t);
      else if(t-stillSince.get(i)>=settle&&!restedAt.has(i))restedAt.set(i,stillSince.get(i));
      last[i]={...p};
      for(let k=i+1;k<run.poses.length;k++){
        const q=run.poses[k];
        if(Math.abs(p.y-q.y)<1&&across(p,q)<1.2)inside.push("D"+(i+1)+" and D"+(k+1)+" at "+t.toFixed(2)+" s");
      }
    });
  }};
}

function scene(space,poses,drop){
  const rows=[],books=[];
  let spent=0;
  const fleet=createFleet(space,poses,row=>rows.push({t:fleet?.clock??0,...row}),()=>{},{energy:createEnergy(space,poses.length,{}),air:()=>calm,sliceMs:4,timer:()=>spent+=0.25,ledger:{record:book=>books.push({...book,t:fleet.clock})}});
  const watch=watchBeside({fleet,poses},hoverOver(space,drop.set));
  const bookOf=(type,id)=>books.find(book=>book.type===type&&book.id===id);
  const runUntil=(seconds,done)=>{
    for(let n=0;n<seconds*60;n++){
      if(done())return true;
      fleet.tick(frame);
      watch.check();
    }
    return done();
  };
  return {
    fleet,watch,runUntil,
    sentTo:id=>rows.find(row=>row.event==="dispatch"&&row.id===id)?.drone,
    collected:id=>bookOf("pickup",id)?.t,
    delivered:id=>bookOf("delivered",id)?.t,
    placed:()=>runUntil(60,()=>!fleet.errands.some(errand=>errand.index>0))
  };
}

test("the drop goes to the drone that came to rest beside it first, not to the one whose errand was made after the holder's",()=>{
  const {space,point}=chicago();
  const drop=point("Gateway Center IV"),far=hoverOver(space,point("The UPS Store").set);
  const poses=[{...far,yaw:0},beside(space,point("BenjYehuda")),beside(space,point("Jimmy John's"))];
  const {fleet,watch,runUntil,sentTo,collected,delivered,placed}=scene(space,poses,drop);
  for(const i of [1,2])assert.equal(fleet.sendTo([i],poses[i].x,poses[i].z,"beside its shop"),null);
  fleet.deliver(order("B1",point("Jersey Mike's Subs"),drop));
  assert.equal(sentTo("B1"),1,"D1 was not sent first");
  assert.ok(placed(),"the other drones never reached their places");
  runUntil(20,()=>false);
  fleet.deliver(order("B2",point("BenjYehuda"),drop));
  assert.equal(sentTo("B2"),2,"D2 was not sent second");
  assert.ok(runUntil(300,()=>collected("B1")),"D1 never collected");
  fleet.deliver(order("B3",point("Jimmy John's"),drop));
  assert.equal(sentTo("B3"),3,"D3 was not sent third");
  assert.ok(runUntil(600,()=>["B1","B2","B3"].every(delivered)),"the three parcels were not all delivered");
  const rested=i=>watch.restedAt.get(i);
  assert.ok(collected("B2")<collected("B1")&&collected("B1")<collected("B3"),"the parcels were not collected in the order B2, B1, B3");
  assert.ok(delivered("B2")<delivered("B1")&&delivered("B2")<delivered("B3"),"D2, holding the drop, did not deliver first");
  assert.ok(rested(0)<delivered("B2")&&rested(2)<delivered("B2"),"D1 and D3 were not both at rest beside the drop when D2 delivered");
  assert.ok(rested(0)<rested(2),"D3 came to rest beside the drop at "+rested(2).toFixed(1)+" s, before D1 at "+rested(0).toFixed(1)+" s");
  assert.ok(delivered("B1")<delivered("B3"),"D1, at rest beside the drop from "+rested(0).toFixed(1)+" s, delivered at "+delivered("B1").toFixed(1)+" s, after D3, at rest from "+rested(2).toFixed(1)+" s and delivered at "+delivered("B3").toFixed(1)+" s");
  assert.deepEqual(watch.inside,[]);
});

test("a drone at rest beside the drop goes before one that was given its stand earlier but is still coming down",()=>{
  const {space,point}=chicago();
  const drop=point("Gateway Center IV"),shop=point("BenjYehuda"),far=hoverOver(space,point("The UPS Store").set);
  const poses=[{...far,yaw:0},beside(space,shop),beside(space,shop,8)];
  const {fleet,watch,runUntil,sentTo,collected,delivered,placed}=scene(space,poses,drop);
  for(const i of [1,2])assert.equal(fleet.sendTo([i],poses[i].x,poses[i].z,"beside its shop"),null);
  fleet.deliver(order("C1",point("Jimmy John's"),drop));
  assert.equal(sentTo("C1"),1,"D1 was not sent first");
  assert.ok(placed(),"the other drones never reached their places");
  runUntil(45,()=>false);
  fleet.deliver(order("C2",shop,drop));
  fleet.deliver(order("C3",shop,drop));
  assert.equal(sentTo("C2"),2,"D2 was not sent second");
  assert.equal(sentTo("C3"),3,"D3 was not sent third");
  assert.ok(runUntil(800,()=>["C1","C2","C3"].every(delivered)),"the three parcels were not all delivered");
  const rested=i=>watch.restedAt.get(i);
  assert.ok(collected("C2")<collected("C3")&&collected("C3")<collected("C1"),"the parcels were not collected in the order C2, C3, C1");
  assert.ok(delivered("C2")<delivered("C1")&&delivered("C2")<delivered("C3"),"D2, holding the drop, did not deliver first");
  assert.ok(rested(0)<delivered("C2"),"D1 was not at rest beside the drop when D2 delivered");
  assert.ok(!(rested(2)<delivered("C2")),"D3, given its stand first, was already at rest beside the drop when D2 delivered");
  assert.ok(delivered("C1")<delivered("C3"),"D1, at rest beside the drop from "+rested(0).toFixed(1)+" s, delivered at "+delivered("C1").toFixed(1)+" s, after D3, still coming down and delivered at "+delivered("C3").toFixed(1)+" s");
  assert.deepEqual(watch.inside,[]);
});
