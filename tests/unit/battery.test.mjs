import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as flight from "../../scripts/flight.js";
import * as energyModel from "../../scripts/energy.js";
import {placeDeliveryPoints} from "../../scripts/delivery.js";
import {openGround} from "../../scripts/city_layer.js";
import * as LW from "../../scripts/living_world.js";
import {droneLimits} from "../../scripts/drone_limits.js";
import {trappedGroup,tokyo,chicago,bayAt439,bayAt1942} from "./rest_groups.mjs";

const {placeChargers,createEnergy,policy,hoverAllowance}=energyModel;
const floor=policy.reserve-hoverAllowance;
const {expedition,airspace,packagesFor,createFleet,SETTLE_EFFORT,SET_DOWN,STAND_BY_S,straightTrack,clearGround,regions}=flight;
const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const frame=1/60;

function atTheEdge(space,group,low,from,to){
  const setsDown=charge=>createEnergy(space,group.length,{levels:group.map(()=>charge)}).setsDown(low,from,to);
  let [low_,high]=[0,100];
  for(let k=0;k<30;k++){const middle=(low_+high)/2;if(setsDown(middle))low_=middle;else high=middle;}
  return high;
}

function heldSearch(group,low,{slice=1e9,effort={each:1,all:1},boxes=[],bodies=[],spare=1.5,edge=0}={}){
  const site=tokyo(2),packages=packagesFor(site,LW.rng(LW.hash(site.seed,"parcels")));
  site.boxes.push(...boxes);
  site.tags.push(...boxes.map(()=>"constructed"));
  const space=airspace(site,packages);
  const poses=group.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const below={x:poses[low].x,y:space.height(poses[low].x,poses[low].z)+.02,z:poses[low].z};
  const probe=createEnergy(space,group.length,{});
  const start=edge?atTheEdge(space,group,low,poses[low],below)+edge:probe.returnCost(below,{payload:0})+policy.reserve+spare;
  const levels=group.map((_,i)=>i===low?start:90);
  const energy=createEnergy(space,group.length,{levels}),lines=[],asked=[];
  let held=true,looks=0,n=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,frame:n}),(title,line)=>lines.push(line),{energy,timer:()=>looks+=held?slice:2,sliceMs:12,settleEffort:()=>held?effort:SETTLE_EFFORT,bodies:(x,z,reach)=>{asked.push({x,z,reach,frame:n});return typeof bodies==="function"?bodies(x,z,reach):bodies;}});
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
  return {space,poses,rows,lines,energy,probe,fleet,below,lowest,run,aloft,asked,release:()=>{held=false;}};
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

test("a drone waiting in the air while a search runs on and on, its charge falling, does not wait for the search: it goes straight down above the reserve",()=>{
  const low=4,{poses,rows,energy,probe,below,lowest,run}=heldSearch(trappedGroup,low,{slice:13,effort:SETTLE_EFFORT,edge:.05});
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

test("a drone on its way down stops in the air when a person comes under it, waits there, and goes on down once they have gone within 5 s",()=>{
  const low=4,people=[],{poses,rows,energy,below,run}=heldSearch(trappedGroup,low,{bodies:people});
  assert.ok(run(600,()=>setDownAt(rows,low)),"D"+(low+1)+" never set down: its charge is "+energy.charge(low).toFixed(2)+"%");
  assert.ok(run(60,()=>poses[low].y<below.y+20),"D"+(low+1)+" never came down to 20 units");
  people.push({x:below.x+.4,z:below.z});
  const heights=[];
  run(4.5,()=>{heights.push(poses[low].y);return false;});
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

test("a drone waiting in the air to charge whose set-down is not yet due never asks who stands on the ground",()=>{
  const low=4,{rows,asked,run,energy}=heldSearch(trappedGroup,low,{edge:1});
  let waited=0;
  run(20,()=>{waited+=energy.recharging(low);return false;});
  assert.ok(waited>=19*60,"D"+(low+1)+" waited to charge for only "+waited+" frames");
  assert.deepEqual(rows.filter(row=>row.event==="setDown").map(row=>"D"+row.drone),[],"a drone set down although it was not due");
  assert.equal(asked.length,0,"it asked "+asked.length+" times");
});

test("once its set-down is due, a waiting drone with a person below it asks who stands near each place it might land on once, within 1.2 units of that place",()=>{
  const low=4,{rows,asked,run}=heldSearch(trappedGroup,low,{bodies:[{x:trappedGroup[4].at[0],z:trappedGroup[4].at[2]}]});
  const setDown=()=>rows.find(row=>row.event==="setDown"&&row.drone===low+1);
  assert.ok(run(600,setDown),"D"+(low+1)+" never set down");
  const before=asked.filter(call=>call.frame<=setDown().frame),points=before.map(call=>call.x.toFixed(4)+","+call.z.toFixed(4));
  assert.ok(before.length>=2,"it asked only "+before.length+" times before it set down");
  assert.deepEqual(before.filter(call=>call.reach!==1.2).map(call=>call.reach),[]);
  assert.deepEqual(points.filter((point,k)=>points.indexOf(point)!==k),[],"it asked about the same place more than once");
  assert.equal(new Set(before.map(call=>call.frame)).size,1,"it asked across frames "+[...new Set(before.map(call=>call.frame))].join(", "));
});

function placesOf(rows,low){
  return rows.filter(row=>row.event==="setDown"&&row.drone===low+1).map(row=>({x:row.at[0],y:row.at[1],z:row.at[2],frame:row.frame}));
}

function comesDown(scene,low,seconds){
  const {poses,energy,space,run,aloft}=scene,still=[];
  let stand=0,longest=0,emptyAloft=0;
  const landed=run(seconds,()=>{
    const p=poses[low],last=still.at(-1);
    stand=last&&last.x===p.x&&last.y===p.y&&last.z===p.z&&aloft(low)?stand+frame:0;
    longest=Math.max(longest,stand);
    if(aloft(low)&&!(energy.charge(low)>0))emptyAloft+=frame;
    still.push({x:p.x,y:p.y,z:p.z});
    return !aloft(low);
  });
  return {landed,longest,emptyAloft,at:{...poses[low]},charge:energy.charge(low),ground:space.height(poses[low].x,poses[low].z)};
}

test("Tokyo seed 2, the trapped group: a person steps under D5's place at 54 s and stays; D5 stands above them no more than about 5 s, chooses the nearest clear place again from where it is, and sets down there away from them, before it runs out",()=>{
  const low=4,people=[],scene=heldSearch(trappedGroup,low,{bodies:people}),{rows,energy,run}=scene;
  run(54,()=>false);
  const first=setDownAt(rows,low);
  assert.ok(first,"D"+(low+1)+" had not begun to set down by 54 s: its charge is "+energy.charge(low).toFixed(2)+"%");
  people.push({x:first.x,z:first.z});
  const down=comesDown(scene,low,600);
  assert.ok(down.landed,"D"+(low+1)+" never came down: it is at "+down.at.y.toFixed(2)+", "+(down.at.y-down.ground).toFixed(2)+" above the ground, at "+down.charge.toFixed(2)+"%");
  assert.ok(down.longest<6,"D"+(low+1)+" stood still in the air for "+down.longest.toFixed(2)+" s");
  assert.ok(Math.hypot(down.at.x-first.x,down.at.z-first.z)>=1.2,"D"+(low+1)+" came down "+Math.hypot(down.at.x-first.x,down.at.z-first.z).toFixed(2)+" from the person");
  assert.ok(down.charge>0&&down.emptyAloft===0,"D"+(low+1)+" ran out in the air");
});

test("Tokyo seed 2, the trapped group: one person stays under D5's first place and another follows it to its second; D5 chooses again each time and sets down clear of both, before it runs out",()=>{
  const low=4,people=[],scene=heldSearch(trappedGroup,low,{bodies:people}),{rows,energy,run}=scene;
  run(54,()=>false);
  const first=setDownAt(rows,low);
  assert.ok(first,"D"+(low+1)+" had not begun to set down by 54 s");
  people.push({x:first.x,z:first.z});
  const moved=()=>placesOf(rows,low).find(place=>Math.hypot(place.x-first.x,place.z-first.z)>=1.2);
  assert.ok(run(60,moved),"D"+(low+1)+" never chose another place: the person has stood under it for 60 s and it is at "+(energy.charge(low)).toFixed(2)+"%");
  const second=moved();
  people.push({x:second.x,z:second.z});
  const down=comesDown(scene,low,600);
  assert.ok(down.landed,"D"+(low+1)+" never came down after the person followed it");
  assert.ok(down.longest<6,"D"+(low+1)+" stood still in the air for "+down.longest.toFixed(2)+" s");
  for(const person of people)assert.ok(Math.hypot(down.at.x-person.x,down.at.z-person.z)>=1.2,"D"+(low+1)+" came down "+Math.hypot(down.at.x-person.x,down.at.z-person.z).toFixed(2)+" from a person");
  assert.ok(down.charge>0&&down.emptyAloft===0,"D"+(low+1)+" ran out in the air");
});

test("a drone whose set-down is due with somebody on every clear place stays above, asks again once a second, and its line says it waits to set down because somebody stands below",()=>{
  const low=4,scene=heldSearch(trappedGroup,low,{bodies:(x,z)=>[{x,z}]}),{poses,rows,lines,fleet,asked,run,energy}=scene;
  const start={...poses[low]};
  run(40,()=>false);
  const from=asked.findIndex(call=>call.frame>=40*60-1);
  run(10,()=>false);
  assert.deepEqual(rows.filter(row=>row.event==="setDown"&&row.drone===low+1).map(row=>row.at),[],"D"+(low+1)+" chose a place with somebody on it");
  assert.ok(Math.hypot(poses[low].x-start.x,poses[low].z-start.z)<1e-9,"D"+(low+1)+" moved sideways");
  const frames=[...new Set(asked.slice(from<0?asked.length:from).map(call=>call.frame))];
  const gaps=frames.slice(1).map((f,k)=>f-frames[k]);
  assert.ok(frames.length>=9&&frames.length<=11,"D"+(low+1)+" asked in "+frames.length+" frames over 10 s");
  assert.deepEqual(gaps.filter(gap=>gap<59),[],"D"+(low+1)+" asked again sooner than a second");
  fleet.status();
  assert.equal(lines.at(-1)?.split(" · ")[0],"D"+(low+1)+" waits to set down: somebody stands below");
  assert.ok(energy.charge(low)>0);
});

test("Tokyo seed 2, the trapped group: D5 on its way down with somebody on every clear place runs out, and at 0% neither the person below nor a stop holds it in the air",()=>{
  let crowded=false;
  const low=4,scene=heldSearch(trappedGroup,low,{bodies:(x,z)=>crowded?[{x,z}]:[]}),{poses,rows,fleet,energy,space,run,aloft}=scene;
  assert.ok(run(600,()=>setDownAt(rows,low)),"D"+(low+1)+" never began to set down");
  crowded=true;
  assert.ok(run(900,()=>!(energy.charge(low)>0)),"D"+(low+1)+" never ran out: it is at "+energy.charge(low).toFixed(2)+"%");
  assert.ok(aloft(low),"D"+(low+1)+" was already down when it ran out");
  run(1,()=>false);
  fleet.stop();
  const heights=[];
  const fell=run(300,()=>!aloft(low)||(heights.push(poses[low].y),false));
  assert.deepEqual(heights.flatMap((y,n)=>n&&y>=heights[n-1]?["still or rising at "+(n*frame).toFixed(2)+" s after the stop"]:[]).slice(0,1),[],"D"+(low+1)+" was held in the air at 0%");
  assert.ok(fell,"D"+(low+1)+" hangs at 0% "+(poses[low].y-space.height(poses[low].x,poses[low].z)).toFixed(2)+" above the ground");
  assert.ok(rows.some(row=>row.event==="empty"&&row.drone===low+1),"no row says it ran out");
});

test("a drone on its way down says it is setting down, and says it has set down only once it is on the ground",()=>{
  const low=4,{poses,rows,lines,fleet,below,run}=heldSearch(trappedGroup,low);
  assert.ok(run(600,()=>setDownAt(rows,low)),"D"+(low+1)+" never began to set down");
  run(2,()=>false);
  assert.ok(poses[low].y>below.y+1,"D"+(low+1)+" was already down");
  fleet.status();
  assert.equal(lines.at(-1)?.split(" · ")[0],"D"+(low+1)+" is setting down on the ground to save its battery");
  assert.ok(run(300,()=>Math.abs(poses[low].y-below.y)<1e-9),"D"+(low+1)+" never came down");
  fleet.status();
  assert.equal(lines.at(-1)?.split(" · ")[0],"D"+(low+1)+SET_DOWN);
});

test("a drone at 0% sinking onto a roof with a person on it is held and moved by no command: one for it alone is refused, and neither a stop for all nor another drone sent out during the stop holds it",()=>{
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const [x,z,,,h]=site.boxes.filter(([,,w,d,top])=>top>2&&w>3&&d>3).find(([bx,bz,,,top])=>space.safe(bx,top+4,bz));
  const [ox,oz]=[[8,0],[-8,0],[0,8],[0,-8]].find(([dx,dz])=>space.safe(x+dx,h+4,z+dz)&&space.safe(x+dx+4,h+4,z+dz));
  const poses=[{x,y:h+4,z,yaw:0},{x:x+ox,y:h+4,z:z+oz,yaw:0}],path=[],replies=[];
  const energy=createEnergy(space,2,{levels:[0,90]});
  const fleet=createFleet(space,poses,()=>{},()=>{},{energy,bodies:()=>[{x,z}]});
  const commands=new Map([[10,"D1 stop"],[20,"D1 back to survey"],[30,"D1 home"],[40,"D1 charge"]]);
  for(let n=0;n<60*60;n++){
    if(commands.has(n))replies.push(fleet.send(commands.get(n)));
    if(n===50)fleet.stop();
    if(n===55)assert.equal(fleet.sendTo([1],x+ox+4,z+oz,"T2"),null);
    fleet.tick(frame);
    path.push({...poses[0]});
  }
  const aloft=p=>p.y-space.height(p.x,p.z)>.05;
  assert.deepEqual(path.filter(p=>p.x!==x||p.z!==z).slice(0,1),[],"it moved sideways");
  assert.deepEqual(path.flatMap((p,n)=>n>1&&aloft(p)&&p.y>=path[n-1].y?["still or rising at frame "+n]:[]).slice(0,1),[],"it was held in the air");
  assert.ok(Math.abs(path.at(-1).y-(space.height(x,z)+.02))<1e-9,"it did not come down onto the roof: "+path.at(-1).y);
  assert.deepEqual(replies,Array(4).fill("Nothing was changed: D1 is at 0%, so it cannot fly."));
});

function drawnRoadOrWater(site,x,z){
  if(site.district)return site.district.roads.some(([w,line])=>line.some((b,k)=>k>0&&gapToSegment(x,z,line[k-1],b)<w/2));
  const u=x/site.scale,v=z/site.scale,{kind,biome:{islands}}=site;
  const riverX=1.65*Math.sin(-v*.39)+.8*Math.cos(v*.55);
  const wet=(["camp","valley"].includes(kind)&&Math.abs(u-riverX)<2.35)||(kind==="coast"&&!islands.some(([cx,cz,rx,rz])=>Math.hypot((u-cx)/rx,(v-cz)/rz)<.74))||(kind==="synevyr"&&Math.max(Math.abs(u),Math.abs(v))<9.4);
  const road=(kind==="fields"&&Math.abs(u)<1.9)||(kind==="canyon"&&Math.abs(u+1.2*Math.sin(v*.43)-.56*Math.cos(v*.67)+2.45*Math.sin(v*.15))<1.55);
  return wet||road;
}

function gapToSegment(x,z,[ax,az],[bx,bz]){
  const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz)));
  return Math.hypot(x-ax-t*dx,z-az-t*dz);
}

test("at every generated kind, seeds 11 to 13, no place a drone may set down has a road or water within 1.1 units, as the page draws them, and every site still has such places",()=>{
  const around=[[0,0],...Array.from({length:32},(_,k)=>[1.1*Math.cos(k*Math.PI/16),1.1*Math.sin(k*Math.PI/16)])];
  const sites=Object.keys(regions).flatMap(kind=>[11,12,13].map(seed=>{
    const site=placeDeliveryPoints(placeChargers(expedition(kind,seed,"small",LW.rng(seed),manifest,{})));
    const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels")))),[x0,x1,z0,z1]=site.extent,spots=[];
    for(let x=x0;x<=x1;x+=2)for(let z=z0;z<=z1;z+=2)if(clearGround(space,{x,y:space.height(x,z)+.02,z}))spots.push({x,z});
    const wrong=spots.filter(({x,z})=>around.some(([dx,dz])=>drawnRoadOrWater(site,x+dx,z+dz)));
    return {name:kind+" "+seed,spots:spots.length,wrong:wrong.length};
  }));
  console.log(sites.map(({name,spots,wrong})=>name+": "+wrong+" of "+spots).join(", "));
  assert.deepEqual(sites.filter(site=>site.wrong).map(({name,spots,wrong})=>name+": "+wrong+" of "+spots+" clear places by a road or water"),[]);
  assert.deepEqual(sites.filter(site=>!site.spots).map(site=>site.name),[],"sites with no clear place left");
});

test("the page draws water, roads and trails at generated sites with biomeGround and the kerb with KERB, the same names the set-down asks",()=>{
  const source=readFileSync(new URL("../../scripts/field_detail.js",import.meta.url),"utf8");
  assert.match(source,/const ground=biomeGround\(site\.kind,site\.biome,x,z\);\s*if\(ground==="water"\)continue;\s*const bare=ground==="road"\|\|ground==="trail";/);
  assert.match(source,/\[\[KERB,"#d9d3c6"\]/);
  assert.doesNotMatch(source,/riverX|islands\.some|Math\.abs\(x\)<1\.9/);
});

function bayScene(scene,called,{looks,effort=null,calm=false,seconds,sendRest=true,levelOf=null}){
  const site=chicago(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=scene.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[],lines=[];
  const probe=createEnergy(space,scene.length,{});
  const levels=scene.map((_,i)=>called.includes(i)?levelOf?.(probe,poses[i])??probe.returnCost(poses[i],{payload:0})+policy.reserve:90);
  const energy=createEnergy(space,scene.length,{levels}),flown=calm?Object.create(energy,{setsDown:{value:()=>false}}):energy;
  let ticks=0,n=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,frame:n}),(title,line)=>lines.push(line),{energy:flown,timer:()=>ticks+=12/looks,sliceMs:12,...(effort?{settleEffort:()=>effort}:{})});
  if(sendRest)scene.forEach(({to},i)=>{if(!called.includes(i))assert.equal(fleet.sendTo([i],to[0],to[2],"T"+(i+1)),null);});
  const target=rows.find(row=>row.event==="dispatch"&&row.drone===1)?.to;
  const onGround=i=>poses[i].y-space.height(poses[i].x,poses[i].z)<=.05;
  const lifts=scene.map(()=>[]),touches=scene.map(()=>[]),emptyInAir=[],charging=scene.map(()=>null);
  let was=scene.map((_,i)=>onGround(i)),arrived=null;
  const run=more=>{
    for(const last=n+more*60;n<last;n++){
      fleet.tick(frame);
      poses.forEach((_,i)=>{
        const down=onGround(i);
        if(was[i]&&!down)lifts[i].push(n*frame);
        if(!was[i]&&down)touches[i].push(n*frame);
        was[i]=down;
        if(!down&&!(energy.charge(i)>0)&&!emptyInAir.includes("D"+(i+1)))emptyInAir.push("D"+(i+1));
      });
      if(n%60===0)energy.snapshot(poses).drones.forEach((what,i)=>{if(what==="charging")charging[i]??=n*frame;});
      if(arrived===null&&target&&Math.hypot(poses[0].x-target[0],poses[0].y-target[1],poses[0].z-target[2])<.05)arrived=n*frame;
    }
  };
  run(seconds);
  const downs=()=>scene.map((_,i)=>rows.filter(row=>row.event==="setDown"&&row.drone===i+1).map(row=>row.frame*frame));
  return {rows,lines,fleet,energy,poses,downs:downs(),lifts,touches,emptyInAir,charging,get arrived(){return arrived;},run,onGround};
}

function unsettled(run,called){
  const states=run.energy.snapshot(run.poses).drones;
  return called.filter(i=>run.charging[i]===null&&states[i]!=="queued"&&!run.rows.some(row=>row.event==="staysDown"&&row.drone===i+1)).map(i=>"D"+(i+1));
}

for(const looks of [1,2,6]){
  test("Chicago seed 3 at 1942 s, D2, D4 and D6 called back together and the rest sent to their places, "+looks+" look"+(looks>1?"s":"")+" a frame: a drone sets down at most once for each way it is given, each reaches its charger or its queue there, nobody is at 0% in the air, and D1 arrives within a fifth of the time it needs when nobody sets down",()=>{
    const called=[1,3,5],calm=bayScene(bayAt1942,called,{looks,calm:true,seconds:400});
    const run=bayScene(bayAt1942,called,{looks,seconds:400});
    assert.deepEqual(called.flatMap(i=>run.downs[i].slice(1).filter((t,k)=>!run.lifts[i].some(lift=>lift>run.downs[i][k]&&lift<t)).map(t=>"D"+(i+1)+" set down again at "+t.toFixed(1)+" s without having left the ground")),[]);
    assert.deepEqual(run.emptyInAir,[]);
    assert.deepEqual(unsettled(run,called),[],"never reached a charger and never said it stays down");
    assert.ok(calm.arrived!==null,"D1 never arrived when nobody set down");
    assert.ok(run.arrived!==null&&run.arrived<=1.2*calm.arrived,"D1 arrived at "+run.arrived+" s, against "+calm.arrived.toFixed(1)+" s when nobody set down");
  });
}

for(const [name,scene,i,lookCounts] of [["439 s",bayAt439,2,[1]],["1942 s",bayAt1942,0,[1,2]],["1942 s",bayAt1942,1,[1,2,6]]]){
  for(const looks of lookCounts){
    test("Chicago seed 3 at "+name+", D"+(i+1)+" alone called back with no way found at all, "+looks+" look"+(looks>1?"s":"")+" a frame: once it has set down it never lifts off",()=>{
      const run=bayScene(scene,[i],{looks,effort:{each:0,all:0},seconds:120,sendRest:false});
      assert.equal(run.downs[i].length,1,"D"+(i+1)+" set down "+run.downs[i].length+" times");
      assert.deepEqual(run.lifts[i].filter(t=>t>(run.downs[i][0]??Infinity)).map(t=>"lifted off at "+t.toFixed(1)+" s"),[]);
      assert.deepEqual(run.emptyInAir,[]);
    });
  }
}

test("a drone on the ground whose way is not found asks for it 10 s after landing, then after 20, 40 and 80 s, and every 80 s after that",()=>{
  const run=bayScene(bayAt439,[2],{looks:1,effort:{each:0,all:0},seconds:400,sendRest:false});
  assert.equal(run.downs[2].length,1,"D3 set down "+run.downs[2].length+" times");
  const asks=run.rows.filter(row=>row.event==="waitsOnGround"&&row.drone===3).map(row=>row.frame*frame);
  const gaps=[run.touches[2][0],...asks].slice(0,6).map((t,k,times)=>k?Math.round(t-times[k-1]):null).slice(1);
  assert.deepEqual(gaps,[STAND_BY_S,2*STAND_BY_S,4*STAND_BY_S,8*STAND_BY_S,8*STAND_BY_S]);
});

test("a drone on the ground whose way needs more than the planning limit asks with twice the limit each time and leaves the ground at the ask that finds it",()=>{
  const run=bayScene(bayAt439,[2],{looks:1,effort:{each:1e5,all:1.5e5},seconds:400,sendRest:false});
  assert.equal(run.downs[2].length,1,"D3 set down "+run.downs[2].length+" times");
  const asks=run.rows.filter(row=>row.event==="waitsOnGround"&&row.drone===3).map(row=>row.frame*frame);
  assert.ok(run.charging[2]!==null,"D3 never reached its charger after "+asks.length+" asks");
  assert.deepEqual(run.lifts[2].filter(t=>t>run.touches[2][0]).map(t=>asks.some(ask=>ask<=t&&t-ask<10)?null:"lifted off at "+t.toFixed(1)+" s, not at an ask").filter(Boolean),[]);
  assert.ok(asks.length>1,"its way was found at its first ask, so this scene does not need a wider limit");
});

test("a drone that sets down with less charge than its way to a charger costs stays on the ground, says so, gives its bay back, and no command lifts it",()=>{
  const run=bayScene(bayAt439,[2],{looks:6,effort:{each:0,all:0},seconds:120,sendRest:false,levelOf:(probe,at)=>probe.returnCost(at,{payload:0})/2});
  assert.equal(run.downs[2].length,1,"D3 set down "+run.downs[2].length+" times");
  assert.ok(run.rows.some(row=>row.event==="staysDown"&&row.drone===3),"no row says it stays down");
  assert.equal(run.energy.recharging(2),false,"it still holds a bay");
  assert.equal(run.fleet.send("D3 home"),"Nothing was changed: D3 stays on the ground: not enough charge to reach a charger.");
  run.fleet.status();
  assert.equal(run.lines.at(-1)?.split(" · ")[0],"D3 stays on the ground: not enough charge to reach a charger");
  for(const command of ["all home","all back to survey","everyone go recharge"]){
    run.fleet.send(command);
    run.run(30);
  }
  assert.deepEqual(run.lifts[2].filter(t=>t>run.downs[2][0]).map(t=>"lifted off at "+t.toFixed(1)+" s"),[]);
  assert.equal(run.energy.recharging(2),false,"it holds a bay after the commands");
  assert.deepEqual(run.emptyInAir,[]);
});

test("a drone on the ground asking for its way leaves the drones standing by in the air on their stand-by: once the search is free they reach their places",()=>{
  const low=4,{poses,rows,run,release,aloft}=heldSearch(trappedGroup,low);
  const landed=()=>rows.some(row=>row.event==="setDown"&&row.drone===low+1)&&!aloft(low);
  assert.ok(run(600,landed),"D"+(low+1)+" never came down");
  run(STAND_BY_S+5,()=>false);
  release();
  const sent=trappedGroup.map(({to},i)=>to&&i!==low?i:null).filter(i=>i!==null);
  const target=i=>rows.findLast(row=>row.event==="dispatch"&&row.drone===i+1).to;
  const there=i=>Math.hypot(poses[i].x-target(i)[0],poses[i].y-target(i)[1],poses[i].z-target(i)[2])<.05;
  assert.ok(run(300,()=>sent.every(there)),"not at their places 300 s after the search was freed: "+sent.filter(i=>!there(i)).map(i=>"D"+(i+1)).join(", "));
});

test("the Flight Record words a set-down, a wait on the ground, a drone that stays down and one that ran out of charge",async()=>{
  const {describeEvent}=await import("../../scripts/lab_controls.js");
  assert.equal(describeEvent({event:"setDown",drone:2,charge:11,at:[1,.87,2]}),"D2 at 11%, setting down to save charge while it waits for its way to the charger");
  assert.equal(describeEvent({event:"waitsOnGround",drone:2,again:20}),"D2 waits on the ground for its way to the charger · it asks again in 20 s");
  assert.equal(describeEvent({event:"staysDown",drone:3,charge:6}),"D3 at 6%"+flight.STAYS_DOWN);
  assert.equal(describeEvent({event:"empty",drone:4,at:[1,.87,2]}),"D4 ran out of charge and came down where it was");
});

test("a drone in Chicago seed 3 called back to charge at 0.5% that runs out of charge while it climbs away brakes within its limits, then comes down and stays down",()=>{
  const site=chicago(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels")))),perMetre=site.city.scale;
  const poses=bayAt439.map(({at:[x,y,z]})=>({x,y,z,yaw:0})),rows=[];
  const energy=createEnergy(space,poses.length,{levels:poses.map((_,i)=>i===0?.5:90)});
  let n=0,ticks=0;
  const fleet=createFleet(space,poses,row=>rows.push({...row,frame:n}),()=>{},{energy,timer:()=>ticks+=2,sliceMs:12});
  const speeds=[];
  let last={...poses[0]};
  for(;n<90*60;n++){
    fleet.tick(frame);
    const p=poses[0];
    speeds.push({flat:[(p.x-last.x)/perMetre/frame,(p.z-last.z)/perMetre/frame],up:(p.y-last.y)/perMetre/frame});
    last={...p};
  }
  const at=rows.find(row=>row.event==="empty"&&row.drone===1)?.frame;
  assert.ok(at!==undefined,"D1 never ran out of charge");
  const after=speeds.slice(at-1),change=(k,s)=>({flat:Math.hypot(s.flat[0]-after[k].flat[0],s.flat[1]-after[k].flat[1])/frame,up:Math.abs(s.up-after[k].up)/frame});
  const steps=after.slice(1).map((s,k)=>change(k,s));
  assert.ok(Math.max(...steps.map(s=>s.flat))<=droneLimits.braking+.02,"D1 stopped across at "+Math.max(...steps.map(s=>s.flat)).toFixed(1)+" m/s²");
  assert.ok(Math.max(...steps.map(s=>s.up))<=droneLimits.liftBraking+.02,"D1 stopped its climb at "+Math.max(...steps.map(s=>s.up)).toFixed(1)+" m/s²");
  assert.ok(poses[0].y-space.height(poses[0].x,poses[0].z)<=.05,"D1 is still in the air");
});
