import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as flight from "../../scripts/flight.js";
import * as energyModel from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds} from "../../scripts/delivery.js";
import {openGround} from "../../scripts/city_layer.js";
import * as LW from "../../scripts/living_world.js";
import {trappedGroup,tokyo} from "./rest_groups.mjs";

const {placeChargers,createEnergy,policy,hoverAllowance}=energyModel;
const floor=policy.reserve-hoverAllowance;
const {expedition,airspace,packagesFor,formation,createFleet,SETTLE_EFFORT,SET_DOWN,straightTrack}=flight;
const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const frame=1/60,blank=new Uint8ClampedArray(160*96*4);
const storm={temperature:5,windSpeed:16,windGust:25,windToward:[1,0]};

function atTheEdge(space,group,low,from,to){
  const setsDown=charge=>createEnergy(space,group.length,{levels:group.map(()=>charge)}).setsDown(low,from,to);
  let [low_,high]=[0,100];
  for(let k=0;k<30;k++){const middle=(low_+high)/2;if(setsDown(middle))low_=middle;else high=middle;}
  return high;
}

function heldSearch(group,low,{slice=1e9,effort={each:1,all:1},boxes=[],bodies=[],spare=1.5,edge=false}={}){
  const site=tokyo(2),packages=packagesFor(site,LW.rng(LW.hash(site.seed,"parcels")));
  site.boxes.push(...boxes);
  site.tags.push(...boxes.map(()=>"constructed"));
  const space=airspace(site,packages);
  const poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const below={x:poses[low].x,y:space.height(poses[low].x,poses[low].z)+.02,z:poses[low].z};
  const probe=createEnergy(space,group.length,{});
  const start=edge?atTheEdge(space,group,low,poses[low],below)+.05:probe.returnCost(below,{payload:0})+policy.reserve+spare;
  const levels=group.map((_,i)=>i===low?start:90);
  const energy=createEnergy(space,group.length,{levels}),lines=[];
  let held=true,looks=0,n=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,frame:n}),(title,line)=>lines.push(line),{energy,timer:()=>looks+=held?slice:2,sliceMs:12,settleEffort:()=>held?effort:SETTLE_EFFORT,bodies:()=>bodies});
  group.forEach(({to},i)=>{if(to&&i!==low)assert.equal(fleet.sendTo([i],to[0],to[1],"T"+(i+1)),null);});
  const aloft=i=>poses[i].y-space.height(poses[i].x,poses[i].z)>.05;
  const lowest=[];
  const run=(seconds,done)=>{
    for(let k=0;k<seconds*60&&!done();k++,n++){
      const before=poses.map(p=>({...p}));
      fleet.tick(frame);
      poses.forEach((p,i)=>{
        const still=p.x===before[i].x&&p.y===before[i].y&&p.z===before[i].z;
        if(aloft(i)&&still&&energy.charge(i)<policy.reserve)lowest.push("D"+(i+1)+" at "+energy.charge(i).toFixed(2)+"% in the air, still, at "+(n*frame).toFixed(1)+" s");
      });
    }
    return done();
  };
  return {space,poses,rows,lines,energy,probe,fleet,below,lowest,run,aloft,release:()=>{held=false;}};
}

test("a drone waiting in the air while its search is held, its charge falling, goes straight down onto clear ground above the reserve, waits there with its motors off, and once the search is free reaches a charger",()=>{
  const low=4,{poses,rows,lines,energy,probe,fleet,below,lowest,run,release}=heldSearch(trappedGroup,low);
  const setDown=()=>rows.find(row=>row.event==="setDown"&&row.drone===low+1);
  assert.ok(run(600,setDown),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  const across=[],paused=[];
  let last=poses[low].y;
  assert.ok(run(120,()=>{
    if(Math.hypot(poses[low].x-below.x,poses[low].z-below.z)>1e-9)across.push(poses[low].x+","+poses[low].z);
    if(poses[low].y>=last&&poses[low].y>below.y+1e-9)paused.push(poses[low].y.toFixed(3));
    last=poses[low].y;
    return Math.abs(poses[low].y-below.y)<1e-9;
  }),"D"+(low+1)+" never came to rest on the ground");
  assert.deepEqual(across.slice(0,3),[],"D"+(low+1)+" moved sideways on its way down");
  assert.deepEqual(paused.slice(1,4),[],"D"+(low+1)+" stopped or rose in the air on its way down");
  const touchdown=energy.charge(low);
  assert.ok(touchdown-probe.returnCost(below,{payload:0})>=floor,"D"+(low+1)+" touched down at "+touchdown.toFixed(2)+"%, short of its way to a charger and the reserve less the hover allowance");
  run(20,()=>false);
  assert.equal(energy.charge(low),touchdown,"the charge fell while D"+(low+1)+" waited on the ground");
  fleet.status();
  assert.ok((lines.at(-1)??"").includes("D"+(low+1)+SET_DOWN),"the status line while D"+(low+1)+" waits on the ground: "+lines.at(-1));
  assert.equal(SET_DOWN," set down on the ground to save its battery: it goes to charge once its way is clear");
  release();
  assert.ok(run(600,()=>energy.snapshot(poses).drones[low]==="charging"),"D"+(low+1)+" never reached a charger once the search was free: "+energy.snapshot(poses).drones[low]);
  assert.ok(energy.charge(low)>=floor,"D"+(low+1)+" reached the charger at "+energy.charge(low).toFixed(2)+"%");
  assert.deepEqual(lowest.slice(0,3),[],"a drone waited in the air under the reserve");
  assert.deepEqual(rows.filter(row=>row.event==="rejected").slice(0,1),[],"the fleet refused a step");
});

for(const [low,below] of [[3,"ground that is not clear"],[1,"the place another drone is sent to"]])test("a drone waiting in the air above "+below+" sets down on the nearest clear ground instead, above the reserve",()=>{
  const {space,poses,rows,energy,probe,lowest,run,aloft}=heldSearch(trappedGroup,low);
  const setDown=()=>rows.find(row=>row.event==="setDown"&&row.drone===low+1);
  const start={...poses[low]};
  assert.ok(run(900,setDown),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%; rows: "+rows.filter(row=>row.drone===low+1).map(row=>row.event).join(" "));
  const [x,y,z]=setDown().at,city=space.site.city;
  assert.ok(Math.hypot(x-start.x,z-start.z)>=1.2,"D"+(low+1)+" set down straight below at "+[x,y,z].join(","));
  assert.ok(openGround(city,city.world,[x,z],1.2,0)&&space.height(x,z)<1,"D"+(low+1)+" set down on ground that is not clear at "+[x,y,z].join(","));
  assert.ok(run(300,()=>!aloft(low)),"D"+(low+1)+" never reached the ground");
  assert.ok(energy.charge(low)-probe.returnCost(setDownAt(rows,low),{payload:0})>=floor,"D"+(low+1)+" touched down at "+energy.charge(low).toFixed(2)+"%, short of its way to a charger and the reserve less the hover allowance");
  assert.deepEqual(lowest.slice(0,3),[],"a drone waited in the air under the reserve");
  assert.deepEqual(rows.filter(row=>row.event==="rejected").slice(0,1),[],"the fleet refused a step");
});

test("a drone at 0% in the air over a roof, with chargers on the site, only ever goes down: it sinks where it is, stays down, a row says so, and it is sent nowhere, not even when told to charge",()=>{
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const [x,z,,,h]=site.boxes.filter(([,,w,d,top])=>top>2&&w>3&&d>3).find(([bx,bz,,,top])=>space.safe(bx,top+4,bz));
  const poses=[{x,y:h+4,z,yaw:0}],rows=[],path=[];
  const energy=createEnergy(space,1,{levels:[0]});
  const fleet=createFleet(space,poses,row=>rows.push(row),()=>{},{energy});
  for(let n=0;n<120*60;n++){
    if(n===90*60)fleet.send("D1 charge");
    fleet.tick(frame);
    path.push({...poses[0]});
  }
  assert.ok(rows.some(row=>row.event==="empty"&&row.drone===1),"no row says it ran out");
  assert.deepEqual(path.filter(p=>p.x!==x||p.z!==z).slice(0,1),[],"it moved sideways");
  assert.deepEqual(path.flatMap((p,n)=>n&&p.y>path[n-1].y?["rose at frame "+n]:[]).slice(0,1),[],"it rose");
  assert.ok(Math.abs(path.at(-1).y-(space.height(x,z)+.02))<1e-9,"it did not come down onto the roof: "+path.at(-1).y);
  assert.equal(energy.charge(0),0,"it gained charge");
});

test("a carrier waiting in the air for the wind whose call back to charge can fly does not set down: it flies to the charger with the parcel aboard",()=>{
  let weather=null;
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=formation(space,space.home,6).map(p=>({...p,yaw:0}));
  const from=site.points.find(point=>point.role==="pickup"),to=site.points.find(point=>point.role==="drop"),parcel=parcelKinds[0];
  const energy=createEnergy(space,6,{levels:Array(6).fill(36)}),rows=[];
  const fleet=createFleet(space,poses,row=>rows.push(row),()=>{},{energy,air:()=>weather});
  fleet.send("survey");
  fleet.deliver({id:"B1",kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600,placed:"auto"});
  const run=(seconds,done)=>{
    for(let n=0;n<seconds*60&&!done();n++){
      fleet.tick(frame);
      if(fleet.scanning)fleet.observe(blank,160,96);
    }
    return done();
  };
  const errand=()=>fleet.errands.find(e=>e.id==="B1");
  const flyingToDrop=()=>{const job=errand();return Boolean(job?.carrying&&!job.winch&&job.set.x===to.set.x&&job.set.z===to.set.z&&Math.hypot(...Object.values(fleet.velocities[job.index]))>1);};
  assert.ok(run(600,flyingToDrop),"the parcel never left the pickup");
  const i=errand().index;
  weather=storm;
  assert.ok(run(1500,()=>energy.snapshot(poses).drones[i]==="charging"),"D"+(i+1)+" never reached a charger: "+energy.snapshot(poses).drones[i]+" at "+energy.charge(i).toFixed(2)+"%");
  assert.deepEqual(rows.filter(row=>row.event==="setDown").map(row=>"D"+row.drone+" at "+row.charge+"%"),[],"a drone set down although its call back could fly");
  assert.equal(errand()?.carrying,true,"D"+(i+1)+" no longer carries the parcel at the charger");
  assert.ok(energy.charge(i)>policy.reserve,"D"+(i+1)+" reached the charger at "+energy.charge(i).toFixed(2)+"%");
});

test("a drone waiting in the air while a search runs on and on, its charge falling, does not wait for the search: it goes straight down above the reserve",()=>{
  const low=4,{poses,rows,energy,probe,below,lowest,run}=heldSearch(trappedGroup,low,{slice:13,effort:SETTLE_EFFORT,edge:true});
  const setDown=()=>rows.find(row=>row.event==="setDown"&&row.drone===low+1);
  assert.ok(run(600,setDown),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  const paused=[];
  let last=poses[low].y;
  assert.ok(run(180,()=>{
    if(poses[low].y>=last&&poses[low].y>below.y+1e-9)paused.push(poses[low].y.toFixed(3));
    last=poses[low].y;
    return Math.abs(poses[low].y-below.y)<1e-9;
  }),"D"+(low+1)+" never came to rest on the ground: it is at "+poses[low].y.toFixed(2)+" with "+energy.charge(low).toFixed(2)+"%");
  assert.deepEqual(paused.slice(1,4),[],"D"+(low+1)+" stopped or rose in the air on its way down");
  assert.ok(energy.charge(low)-probe.returnCost(setDownAt(rows,low),{payload:0})>=floor,"D"+(low+1)+" touched down at "+energy.charge(low).toFixed(2)+"%, short of its way to a charger and the reserve less the hover allowance");
  assert.deepEqual(lowest.slice(0,3),[],"a drone waited in the air under the reserve");
  assert.deepEqual(rows.filter(row=>row.event==="rejected").slice(0,1),[],"the fleet refused a step");
});

function setDownAt(rows,low){
  const row=rows.find(row=>row.event==="setDown"&&row.drone===low+1);
  return row&&{x:row.at[0],y:row.at[1],z:row.at[2]};
}

function unsafeOnTheWay(space,from,place){
  const above={x:place.x,y:from.y,z:place.z},steps=400;
  return [[from,above],[above,place]].flatMap(([a,b])=>Array.from({length:steps+1},(_,k)=>({x:a.x+(b.x-a.x)*k/steps,y:a.y+(b.y-a.y)*k/steps,z:a.z+(b.z-a.z)*k/steps})))
    .filter(p=>!space.safe(p.x,p.y,p.z)).map(p=>[p.x,p.y,p.z].map(v=>v.toFixed(2)).join(","));
}

test("a drone waiting low in the air with a lamp post between it and the nearest clear ground flies to clear ground it reaches without passing the post",()=>{
  const low=3,[x,,z]=trappedGroup[low].at,ground=.85,y=ground+1.15;
  const group=trappedGroup.map((drone,i)=>i===low?{...drone,at:[x,y,z]}:drone);
  const post=[x+1.8,z,.05,.05,ground+1.65];
  const {space,poses,rows,energy,lowest,run}=heldSearch(group,low,{boxes:[post]});
  const start={...poses[low]};
  assert.ok(!space.safe(x+1.8,y,z)&&space.safe(x,y,z),"the post does not stand in the drone's way at its height");
  assert.ok(run(900,()=>setDownAt(rows,low)),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  assert.deepEqual(unsafeOnTheWay(space,start,setDownAt(rows,low)).slice(0,3),[],"the straight way to "+JSON.stringify(setDownAt(rows,low))+" passes the post");
  assert.deepEqual(lowest.slice(0,3),[],"a drone waited in the air under the reserve");
});

test("a drone waiting in the air above a person or a machine on the ground sets down on clear ground away from them",()=>{
  const low=4,[x,,z]=trappedGroup[low].at,person={x,z};
  const {rows,energy,run}=heldSearch(trappedGroup,low,{bodies:[person]});
  assert.ok(run(900,()=>setDownAt(rows,low)),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  const place=setDownAt(rows,low);
  assert.ok(Math.hypot(place.x-person.x,place.z-person.z)>=1.2,"D"+(low+1)+" set down "+Math.hypot(place.x-person.x,place.z-person.z).toFixed(2)+" from the person below it");
});

test("a drone waiting high above a wide roof, whose nearest clear ground is about 24 units away, still has its way to a charger and the reserve when it lands there",()=>{
  const low=4,[x,,z]=trappedGroup[low].at,roof=[x,z,36,36,.6];
  const {space,poses,rows,energy,probe,run}=heldSearch(trappedGroup,low,{boxes:[roof],spare:4});
  assert.ok(space.height(x,z)>=1,"the roof does not cover the ground below the drone");
  assert.ok(run(900,()=>setDownAt(rows,low)),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  const place=setDownAt(rows,low),away=Math.hypot(place.x-x,place.z-z);
  assert.ok(away>18,"the clear ground is only "+away.toFixed(1)+" units away");
  assert.ok(run(300,()=>Math.abs(poses[low].y-place.y)<1e-9),"D"+(low+1)+" never came to rest on the ground");
  const left=energy.charge(low)-probe.returnCost(place,{payload:0});
  assert.ok(left>=floor,"D"+(low+1)+" landed "+away.toFixed(1)+" units away with "+energy.charge(low).toFixed(2)+"%, which leaves "+left.toFixed(2)+"% after its way to a charger");
});

test("a drone on its way down stops in the air when a person comes under it, waits there, and goes on down once they have gone",()=>{
  const low=4,people=[],{poses,rows,energy,below,run}=heldSearch(trappedGroup,low,{bodies:people});
  assert.ok(run(600,()=>setDownAt(rows,low)),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  assert.ok(run(60,()=>poses[low].y<below.y+20),"D"+(low+1)+" never came down to 20 units");
  people.push({x:below.x+.4,z:below.z});
  const heights=[];
  run(30,()=>{heights.push(poses[low].y);return false;});
  const stopped=heights.findIndex((y,n)=>n&&y===heights[n-1]);
  assert.ok(stopped>=0,"D"+(low+1)+" never stopped with the person below it: it is at "+poses[low].y.toFixed(2));
  assert.deepEqual(heights.slice(stopped).filter(y=>y!==heights[stopped]).slice(0,1),[],"D"+(low+1)+" moved again while the person stood below it");
  assert.ok(heights.at(-1)>below.y+15,"D"+(low+1)+" stopped only at "+heights.at(-1).toFixed(2));
  people.length=0;
  assert.ok(run(60,()=>Math.abs(poses[low].y-below.y)<1e-9),"D"+(low+1)+" never came down once the person had gone: it is at "+poses[low].y.toFixed(2));
});

function firstFrame(track,reached){
  for(let n=0;n<=track.end;n++)if(reached(track.data.subarray(n*7,n*7+7)))return n;
  return -1;
}

function startingLater(track,frames){
  const data=new Float64Array((track.end+1+frames)*7);
  for(let n=0;n<frames;n++)data.set([track.data[0],track.data[1],track.data[2],0,0,0,track.data[6]],n*7);
  data.set(track.data,frames*7);
  return {data,top:-1,end:track.end+frames};
}

test("the check a drone makes before it starts down finds a level flight that crosses its column at the same moment and height, and not one that passes above it or before it",()=>{
  const down=straightTrack({x:0,y:10,z:0},{x:0,y:0,z:0},{speed:1,speedUp:1.25,braking:1.25},0);
  const level=y=>straightTrack({x:-6,y,z:0},{x:6,y,z:0},{speed:15,speedUp:4,braking:5},0);
  const meetAt=firstFrame(down,([,y])=>y<=5),crossesAt=firstFrame(level(5),([x])=>x>=0);
  assert.ok(meetAt>crossesAt,"the descent reaches 5 units before the crossing flight could");
  const timed=y=>startingLater(level(y),meetAt-crossesAt);
  assert.ok(flight.conflictAt(down,[timed(5)])>=0,"a flight across the column at 5 units when the drone is there is not found");
  assert.ok(flight.conflictAt(down,[timed(5.5)])>=0,"a flight across the column half a unit above the drone is not found");
  assert.equal(flight.conflictAt(down,[timed(12)]),-1,"a flight 2 units above the start of the descent is found");
  assert.equal(flight.conflictAt(down,[level(5)]),-1,"a flight across the column long before the drone comes down to it is found");
});

test("a drone called back and waiting in the air whose way is found within the hover allowance, a tenth of the reserve, does not set down",()=>{
  const low=4,{poses,rows,energy,run,release}=heldSearch(trappedGroup,low);
  run(8,()=>false);
  release();
  assert.ok(run(600,()=>energy.snapshot(poses).drones[low]==="charging"),"D"+(low+1)+" never reached a charger: "+energy.snapshot(poses).drones[low]);
  assert.deepEqual(rows.filter(row=>row.event==="setDown").map(row=>"D"+row.drone+" at "+row.charge+"%"),[],"a drone set down although its way was found within the hover allowance");
});
