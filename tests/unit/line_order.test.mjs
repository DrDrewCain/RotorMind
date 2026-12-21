import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {citySite} from "../../scripts/city_layer.js";
import {airspace,packagesFor,createFleet,flownPath,SETTLE_EFFORT} from "../../scripts/flight.js";
import {placeChargers,createEnergy} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds,hoverOver} from "../../scripts/delivery.js";
import * as LW from "../../scripts/living_world.js";
import {chicago as chicagoSeed,bayAt1942} from "./rest_groups.mjs";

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

function twoWaiting(levelD1){
  const site=chicagoSeed(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const group=[3,1,0,4,5,2].map(k=>bayAt1942[k]),poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[],books=[];
  const energy=createEnergy(space,poses.length,{levels:poses.map((_,i)=>i===0?levelD1:90)});
  const pass=(...args)=>energy.due(...args);
  let due=pass,held=false,ticks=0,n=0;
  const plan=Object.create(energy,{due:{value:(...args)=>due(...args)}});
  const fleet=createFleet(space,poses,row=>rows.push({...row,t:n*frame}),()=>{},{energy:plan,timer:()=>ticks+=held?1e9:2,sliceMs:12,settleEffort:()=>held?{each:0,all:0}:SETTLE_EFFORT,ledger:{record:book=>books.push({...book,t:n*frame})}});
  const shop=name=>site.points.find(point=>point.name===name),drop=shop("Gateway Center IV"),over=hoverOver(space,drop.set),beside=[[over.x+.4,over.z],[over.x,over.z+.4]];
  const bay=site.chargers.find(charger=>charger.id==="C14").bays[0];
  [[2,0],[3,4],[4,5]].forEach(([i,k])=>assert.equal(fleet.sendTo([i],bayAt1942[k].to[0],bayAt1942[k].to[2],"T"+(i+1)),null));
  assert.equal(fleet.sendTo([1],...beside[0],"beside the drop"),null);
  const onGround=i=>poses[i].y-space.height(poses[i].x,poses[i].z)<=.05;
  const rested=new Map(),last=poses.map(p=>({...p})),lifts=poses.map(()=>[]),emptyInAir=[];
  let crowding=true,was=poses.map((_,i)=>onGround(i));
  const carrying=(i,id)=>fleet.errands.some(errand=>errand.index===i&&errand.id===id&&errand.carrying);
  const run=(seconds,done=()=>false)=>{
    for(const end=n+seconds*60;n<end&&!done();n++){
      if(crowding&&n%180===0)assert.equal(fleet.sendTo([1],...beside[(n/180)%2],"beside the drop"),null);
      fleet.tick(frame);
      const loaded=new Set(fleet.errands.filter(errand=>errand.carrying).map(errand=>errand.index));
      poses.forEach((p,i)=>{
        const still=p.x===last[i].x&&p.y===last[i].y&&p.z===last[i].z,off=Math.hypot(p.x-over.x,p.z-over.z),down=onGround(i);
        if(still&&loaded.has(i)&&off>1&&off<10&&!rested.has(i))rested.set(i,n*frame);
        if(was[i]&&!down)lifts[i].push(n*frame);
        if(!down&&!(energy.charge(i)>0)&&!emptyInAir.includes("D"+(i+1)))emptyInAir.push("D"+(i+1));
        was[i]=down;last[i]={...p};
      });
    }
    return done();
  };
  const parcel=parcelKinds[0],order=(id,from)=>({id,kind:"deliver",from:shop(from),to:drop,parcel,payload:parcel.kg,due:3600});
  assert.equal(fleet.deliver(order("W1","Jimmy John's")),null);
  assert.equal(rows.find(row=>row.event==="dispatch"&&row.id==="W1")?.drone,1,"D1 was not sent for W1");
  assert.ok(run(300,()=>rested.has(0)),"D1 never came to rest beside the drop");
  assert.equal(fleet.deliver(order("W3","Jersey Mike's Subs")),null);
  assert.equal(rows.find(row=>row.event==="dispatch"&&row.id==="W3")?.drone,4,"D4 was not sent for W3");
  assert.ok(run(600,()=>rested.has(3)),"D4 never came to rest beside the drop");
  assert.ok(rested.get(0)<rested.get(3),"D1 did not wait longer than D4");
  const delivered=id=>books.find(book=>book.type==="delivered"&&book.id===id)?.t;
  const below=()=>({x:poses[0].x,y:space.height(poses[0].x,poses[0].z)+.02,z:poses[0].z});
  const wayCost=()=>energy.pathCost({x:poses[0].x,y:space.height(poses[0].x,poses[0].z),z:poses[0].z},[{x:bay.x,y:bay.y,z:bay.z}],{payload:parcel.kg});
  const quiet={leave:[],moves:[],back:[],checked:false};
  return {space,shop,fleet,energy,poses,rows,run,onGround,carrying,delivered,lifts,emptyInAir,wayCost,below,
    noCalls(){due=()=>quiet;},calls(){due=pass;},callD1(){due=(poses,dt,keep,need)=>{const result=pass(poses,dt,keep,need);if(!result.checked)return result;due=pass;return {...result,leave:[...result.leave,energy.request(0,poses[0])]};};},
    hold(on){held=on;},
    free(){crowding=false;assert.equal(fleet.sendTo([1],space.home.x,space.home.z,"home"),null);return n*frame;},
    get t(){return n*frame;}};
}

test("Chicago seed 3, D1 waiting longest and D4 next beside Gateway Center IV while D2 is pinned over it: a typed hold for D1 is refused while it carries, and a Stop holds the line only while it lasts, with D1 still first",()=>{
  const scene=twoWaiting(90),{fleet,run,delivered}=scene;
  assert.match(fleet.send("D1 hold")??"",/Nothing was changed/);
  assert.ok(scene.carrying(0,"W1"),"the typed hold took W1 from D1");
  assert.equal(fleet.send("stop"),null);
  run(2);
  const freed=scene.free(),stopped=scene.poses.map(p=>({...p}));
  run(20);
  assert.deepEqual([0,3].filter(i=>Math.hypot(scene.poses[i].x-stopped[i].x,scene.poses[i].y-stopped[i].y,scene.poses[i].z-stopped[i].z)>0).map(i=>"D"+(i+1)+" moved during the stop"),[]);
  assert.equal(fleet.send("resume"),null);
  const resumed=scene.t;
  assert.ok(run(600,()=>delivered("W1")!==undefined&&delivered("W3")!==undefined),"W1 and W3 were not both delivered");
  assert.ok(delivered("W1")<delivered("W3"),"D4 delivered before D1, which waited longest and could take the drop after the stop");
  assert.ok(delivered("W1")-resumed<120,"D1 delivered "+(delivered("W1")-resumed).toFixed(1)+" s after the resume");
  assert.ok(freed<resumed);
});


test("Chicago seed 3, the same line: D1, waiting longest, is called to charge with its parcel aboard; it leaves the line, and when D2 leaves the drop D4 takes it while D1 is away charging",()=>{
  const scene=twoWaiting(90);
  scene.callD1();
  assert.ok(scene.run(30,()=>scene.rows.some(row=>row.event==="charge"&&row.drone===1)),"D1 was not called to charge");
  const freed=scene.free(),away=scene.energy.snapshot(scene.poses).drones[0];
  assert.ok(["to charger","queued","charging"].includes(away),"D1 is "+away+" when the drop frees");
  assert.ok(scene.carrying(0,"W1"),"D1 left its parcel");
  assert.ok(scene.run(600,()=>scene.delivered("W1")!==undefined&&scene.delivered("W3")!==undefined),"W1 and W3 were not both delivered");
  assert.ok(scene.delivered("W3")<scene.delivered("W1"),"D1, away charging, took the drop before D4");
  assert.ok(scene.delivered("W3")-freed<120,"D4 delivered "+(scene.delivered("W3")-freed).toFixed(1)+" s after the drop freed");
});

test("Chicago seed 3, the same line: D1, waiting longest, is called to charge only once its set-down is due, cannot find its way and sets down; while it waits on the ground, D4 takes the drop when D2 leaves",()=>{
  const scene=twoWaiting(45),{space,shop,fleet,energy,poses,rows,run}=scene;
  scene.noCalls();
  assert.ok(run(1500,()=>energy.setsDown(0,poses[0],scene.below())),"D1's set-down never came due");
  assert.ok(energy.charge(0)>2*scene.wayCost(),"D1 would stay down for good, which is the next test");
  scene.hold(true);
  const far=hoverOver(space,shop("The UPS Store").set);
  assert.equal(fleet.sendTo([4],far.x,far.z,"far"),null);
  run(.5);
  scene.calls();
  assert.ok(run(300,()=>rows.some(row=>row.event==="setDown"&&row.drone===1)&&scene.onGround(0)),"D1 did not set down");
  assert.ok(!rows.some(row=>row.event==="staysDown"&&row.drone===1),"D1 stays down for good");
  scene.hold(false);
  const freed=scene.free();
  assert.ok(run(600,()=>scene.delivered("W3")!==undefined),"D4 never delivered W3");
  assert.ok(!(scene.delivered("W1")<scene.delivered("W3")),"D1 took the drop before D4");
  assert.ok(scene.delivered("W3")-freed<120,"D4 delivered "+(scene.delivered("W3")-freed).toFixed(1)+" s after the drop freed");
  assert.deepEqual(scene.emptyInAir,[]);
});

test("Chicago seed 3, the same line: D1, waiting longest, is called to charge only when its charge is below the way from the ground to its charger and stays down for lack of charge; when D2 leaves the drop, D4 takes it and D1 stays on the ground with its parcel",()=>{
  const scene=twoWaiting(45),{space,shop,fleet,energy,rows,run}=scene;
  scene.noCalls();
  assert.ok(run(1500,()=>energy.charge(0)<scene.wayCost()+4),"D1's charge never fell to 4% above its way to a charger");
  scene.hold(true);
  const far=hoverOver(space,shop("The UPS Store").set);
  assert.equal(fleet.sendTo([4],far.x,far.z,"far"),null);
  run(.5);
  scene.calls();
  assert.ok(run(300,()=>rows.some(row=>row.event==="staysDown"&&row.drone===1)||rows.some(row=>row.event==="empty"&&row.drone===1)),"D1 neither stayed down nor ran out");
  assert.ok(rows.some(row=>row.event==="staysDown"&&row.drone===1),"D1 ran out at "+rows.find(row=>row.event==="empty"&&row.drone===1)?.t.toFixed(1)+" s before it stayed down");
  assert.deepEqual(scene.emptyInAir,[]);
  scene.hold(false);
  const freed=scene.free();
  assert.ok(run(600,()=>scene.delivered("W3")!==undefined),"D4 never delivered W3");
  assert.ok(scene.delivered("W3")-freed<120,"D4 delivered "+(scene.delivered("W3")-freed).toFixed(1)+" s after the drop freed");
  assert.deepEqual(scene.lifts[0].filter(t=>t>freed).map(t=>"D1 left the ground at "+t.toFixed(1)+" s"),[]);
  assert.ok(scene.carrying(0,"W1"),"the parcel did not stay with D1");
});

test("Chicago seed 3, the same line: D1, waiting longest, runs out of charge and comes down; when D2 leaves the drop, D4 takes it and D1 stays on the ground with its parcel",()=>{
  const scene=twoWaiting(45),{rows,run}=scene;
  scene.noCalls();
  assert.ok(run(1500,()=>rows.some(row=>row.event==="empty"&&row.drone===1)&&scene.onGround(0)),"D1 did not run out and come down");
  const freed=scene.free();
  assert.ok(run(600,()=>scene.delivered("W3")!==undefined),"D4 never delivered W3");
  assert.ok(scene.delivered("W3")-freed<120,"D4 delivered "+(scene.delivered("W3")-freed).toFixed(1)+" s after the drop freed");
  assert.deepEqual(scene.lifts[0].filter(t=>t>freed).map(t=>"D1 left the ground at "+t.toFixed(1)+" s"),[]);
  assert.ok(scene.carrying(0,"W1"),"the parcel did not stay with D1");
});

test("Chicago seed 3, two waiters for one shop: the first, held by a typed hold before it collects, gives up its order and leaves the line, and the next waiter collects when the shop frees",()=>{
  const site=chicagoSeed(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const group=[3,1,0,4,5,2].map(k=>bayAt1942[k]),poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[],books=[];
  let ticks=0,n=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,t:n*frame}),()=>{},{energy:createEnergy(space,poses.length,{}),timer:()=>ticks+=2,sliceMs:12,settleEffort:()=>SETTLE_EFFORT,ledger:{record:book=>books.push({...book,t:n*frame})}});
  const shop=name=>site.points.find(point=>point.name===name),from=shop("Jimmy John's"),to=shop("Gateway Center IV"),over=hoverOver(space,from.set),beside=[[over.x+.4,over.z],[over.x,over.z+.4]];
  [[2,0],[3,4],[4,5]].forEach(([i,k])=>assert.equal(fleet.sendTo([i],bayAt1942[k].to[0],bayAt1942[k].to[2],"T"+(i+1)),null));
  assert.equal(fleet.sendTo([1],...beside[0],"beside the shop"),null);
  const waiting=new Map(),last=poses.map(p=>({...p}));
  let crowding=true;
  const run=(seconds,done=()=>false)=>{
    for(const end=n+seconds*60;n<end&&!done();n++){
      if(crowding&&n%180===0)assert.equal(fleet.sendTo([1],...beside[(n/180)%2],"beside the shop"),null);
      fleet.tick(frame);
      poses.forEach((p,i)=>{
        const still=p.x===last[i].x&&p.y===last[i].y&&p.z===last[i].z,off=Math.hypot(p.x-over.x,p.z-over.z);
        const job=fleet.errands.find(errand=>errand.index===i&&["V1","V3"].includes(errand.id)&&!errand.carrying);
        if(still&&job&&off>1&&off<10&&!waiting.has(i))waiting.set(i,n*frame);
        last[i]={...p};
      });
    }
    return done();
  };
  const parcel=parcelKinds[0],order=id=>({id,kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600});
  const sentFor=id=>rows.filter(row=>row.event==="dispatch"&&row.id===id).map(row=>row.drone-1);
  assert.equal(fleet.deliver(order("V1")),null);
  const first=sentFor("V1")[0];
  assert.ok(first!==undefined&&first!==1,"V1 was not sent to a drone other than D2");
  assert.ok(run(600,()=>waiting.has(first)),"D"+(first+1)+" never waited beside the shop");
  assert.equal(fleet.deliver(order("V3")),null);
  const second=sentFor("V3")[0];
  assert.ok(second!==undefined&&second!==1&&second!==first,"V3 was not sent to a third drone");
  assert.ok(run(600,()=>waiting.has(second)),"D"+(second+1)+" never waited beside the shop");
  assert.ok(waiting.get(first)<waiting.get(second));
  assert.equal(fleet.send("D"+(first+1)+" hold"),null);
  assert.ok(!fleet.errands.some(errand=>errand.index===first&&errand.id==="V1"),"the hold did not take V1 from D"+(first+1));
  run(2);
  crowding=false;
  assert.equal(fleet.sendTo([1],space.home.x,space.home.z,"home"),null);
  const freed=n*frame,collected=id=>books.find(book=>book.type==="pickup"&&book.id===id);
  assert.ok(run(300,()=>collected("V3")!==undefined),"V3 was not collected after the shop freed");
  assert.equal(collected("V3").vehicle,"D"+(second+1));
  assert.ok(collected("V3").t-freed<120,"V3 was collected "+(collected("V3").t-freed).toFixed(1)+" s after the shop freed");
  assert.ok(!books.some(book=>book.type==="pickup"&&book.id==="V1"&&book.vehicle==="D"+(first+1)),"the held drone collected V1");
});
