import test from "node:test";
import assert from "node:assert/strict";
import {cityLife} from "../../scripts/city_life.js";

const GUEST_R=.45,ROVER_HALF=.4,ROVER_SPEED=1.7,DT=1/30;

function straightRoad(width,oneway){
  const xs=[-150,-100,-50,0,50,100,150],points=xs.map(x=>[x,0]);
  const nodes=[{id:0,x:-150,z:0,degree:1},{id:1,x:150,z:0,degree:1}];
  const edge={kind:"road",class:"residential",points,length:300,width,oneway,id:"w1",name:null,from:0,to:1,edge:0,tunnel:false,bridge:false,layer:0,deck:0,y:points.map(()=>0)};
  return {nodes,edges:[edge],levels:[],join:.25};
}

function rectGap(car,x,z){
  const dx=x-car.pose.x,dz=z-car.pose.z,cs=Math.cos(car.pose.yaw),sn=Math.sin(car.pose.yaw);
  return Math.hypot(Math.max(0,Math.abs(dx*cs+dz*sn)-car.length/2),Math.max(0,Math.abs(-dx*sn+dz*cs)-car.half));
}

function drive({width,oneway,cars,seconds,seed=3}){
  const life=cityLife(straightRoad(width,oneway),{scale:1,seed,cars,people:0});
  const guest={x:-60,z:width/2-.6};
  const seen={touches:0,passes:0,beside:[],across:[],meets:0,refusals:0,longestStill:0};
  const state=new Map();
  for(let t=0;t<seconds;t+=DT){
    guest.x+=ROVER_SPEED*DT;
    life.focusOn([{x:guest.x,z:guest.z}]);
    life.share([{x:guest.x,z:guest.z}]);
    const before=new Map(life.cars.map(c=>[c,{odo:c.odo,x:c.pose.x}]));
    life.step(DT);
    const east=life.cars.filter(c=>c.way&&Math.cos(c.pose.yaw)>.9),west=life.cars.filter(c=>c.way&&Math.cos(c.pose.yaw)<-.9);
    for(const car of life.cars){
      if(!car.way)continue;
      if(rectGap(car,guest.x,guest.z)<ROVER_HALF)seen.touches++;
      seen.longestStill=Math.max(seen.longestStill,car.stuck);
    }
    for(const car of east){
      const was=before.get(car),speed=was&&car.odo>=was.odo?(car.odo-was.odo)/DT:null,mine=state.get(car)??{behind:false,odo:-1};
      if(car.odo<mine.odo)mine.behind=false;
      mine.odo=car.odo;
      const front=car.pose.x+car.length/2,rear=car.pose.x-car.length/2;
      if(front<guest.x-GUEST_R)mine.behind=true;
      if(mine.behind&&rear>guest.x+GUEST_R){seen.passes++;mine.behind=false;}
      if(Math.abs(car.pose.x-guest.x)<car.length/2&&speed!==null)seen.beside.push({gap:Math.abs(guest.z-car.pose.z)-car.half-GUEST_R,speed});
      const across=car.pose.z-car.half<-1e-6;
      if(across&&west.some(w=>Math.abs(w.pose.x-car.pose.x)<(w.length+car.length)/2+2))seen.meets++;
      if(across)seen.across.push(car.pose.z-car.half);
      if(!across&&front<guest.x-GUEST_R&&guest.x-GUEST_R-front<10&&west.some(w=>w.pose.x>car.pose.x&&w.pose.x-car.pose.x<60))seen.refusals++;
      state.set(car,mine);
    }
  }
  return seen;
}

test("a car passes a machine at the edge when the street has room, at least 1.5 m from it at full speed",()=>{
  const seen=drive({width:6,oneway:true,cars:[["hatchback",3,4.4,.92],["bus",1,12,1.44]],seconds:90});
  assert.ok(seen.passes>=3,"only "+seen.passes+" passes");
  assert.ok(seen.beside.some(b=>b.speed>7.9),"no car passed at full speed");
  assert.equal(seen.touches,0);
  const tight=seen.beside.filter(b=>b.gap<1-1e-6),fast=seen.beside.filter(b=>b.speed>7.9&&b.gap<1.5-1e-6);
  assert.deepEqual({tight:tight.length,fast:fast.length},{tight:0,fast:0});
});

test("where the street gives less than 1.5 m a car passes slower, never closer than 1 m",()=>{
  const seen=drive({width:4.5,oneway:true,cars:[["hatchback",3,4.4,.92]],seconds:90});
  assert.ok(seen.passes>=1,"only "+seen.passes+" passes");
  assert.equal(seen.touches,0);
  const narrow=seen.beside.filter(b=>b.gap<1.5-1e-6);
  assert.ok(narrow.length>0,"no pass closer than 1.5 m");
  assert.deepEqual(narrow.filter(b=>b.gap<1-1e-6||b.speed>7.9),[]);
});

test("on a narrow one-way street without room a car keeps following the machine",()=>{
  const seen=drive({width:4.1,oneway:true,cars:[["hatchback",3,4.4,.92],["bus",1,12,1.44]],seconds:60});
  assert.equal(seen.passes,0);
  assert.equal(seen.touches,0);
  assert.ok(seen.longestStill<5,"a car stood "+seen.longestStill.toFixed(1)+" s");
});

test("a car uses the other lane to pass only when nothing is coming for as long as the pass takes",()=>{
  const seen=drive({width:8,oneway:false,cars:[["hatchback",10,4.4,.92],["bus",2,12,1.44]],seconds:150});
  assert.ok(seen.passes>=2,"only "+seen.passes+" passes");
  assert.ok(seen.across.length>0,"no pass used the other lane");
  assert.ok(seen.refusals>0,"no car waited for an oncoming car");
  assert.equal(seen.meets,0);
  assert.equal(seen.touches,0);
});
