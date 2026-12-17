import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {cityArea,streetGraph} from "../../scripts/city_layer.js";
import {cityLife,LIFE_CLASSES} from "../../scripts/city_life.js";

const area=cityArea(JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url)))),0);
const graph=streetGraph(area);
const SIGHT_M=112,DT=1/30;

function watch(life,seconds,seen,each=()=>{}){
  const bodies=()=>[...life.cars,...life.walkers];
  const out={moves:0,inSight:[],uncounted:[],step:0};
  let before=new Map();
  for(let t=0;t<seconds;t+=DT){
    life.step(DT);
    for(const b of bodies()){
      const was=before.get(b);
      if(!was)continue;
      const jump=Boolean(was.way)!==Boolean(b.way)||Boolean(b.way)&&Math.hypot(b.pose.x-was.x,b.pose.z-was.z)>3*area.scale;
      const counted=b.placed!==was.placed;
      if(jump&&!counted)out.uncounted.push([+t.toFixed(2),+was.x.toFixed(1),+was.z.toFixed(1)]);
      if(counted)out.moves++;
      if((jump||counted)&&(was.way&&seen(was.x,was.z)||b.way&&seen(b.pose.x,b.pose.z)))out.inSight.push([+t.toFixed(2),+was.x.toFixed(1),+was.z.toFixed(1)]);
      if(b.way&&was.way&&!counted)out.step=Math.max(out.step,Math.hypot(b.pose.x-was.x,b.pose.z-was.z));
    }
    each(life,t);
    before=new Map(bodies().map(b=>[b,{way:b.way,x:b.pose.x,z:b.pose.z,placed:b.placed}]));
  }
  return out;
}

test("no car or person is put somewhere else or taken away within sight of a machine, and every such move is counted",()=>{
  const machine={x:-150,z:40},seen=(x,z)=>Math.hypot(x-machine.x,z-machine.z)<SIGHT_M*area.scale;
  const life=cityLife(graph,{scale:area.scale,seed:3,radius:170*area.scale,unseen:(x,z)=>!seen(x,z)});
  life.focusOn([machine]);
  const out=watch(life,240,seen);
  assert.ok(out.moves>20,"only "+out.moves+" bodies were moved elsewhere");
  assert.deepEqual({inSight:out.inSight.slice(0,5),uncounted:out.uncounted.slice(0,5)},{inSight:[],uncounted:[]});
  assert.ok(out.step<1,"a body moved "+out.step.toFixed(2)+" in one step without being counted");
});

function narrowRoad(){
  const points=[-150,-100,-50,0,50,100,150].map(x=>[x,0]);
  const nodes=[{id:0,x:-150,z:0,degree:1},{id:1,x:150,z:0,degree:1}];
  return {nodes,edges:[{kind:"road",class:"residential",points,length:300,width:4.4,oneway:false,id:"w1",name:null,from:0,to:1,edge:0,tunnel:false,bridge:false,layer:0,deck:0,y:points.map(()=>0)}],levels:[],join:.25};
}

test("a car held where it can be seen turns round instead of vanishing",()=>{
  const life=cityLife(narrowRoad(),{scale:1,seed:2,cars:[["hatchback",3,4.4,.92]],people:0,unseen:()=>false});
  const turned=new Set();
  let longest=0,swing=0;
  const heading=new Map(),lastYaw=new Map();
  life.focusOn([{x:0,z:0}]);
  life.share([{x:0,z:1.1}]);
  const out=watch(life,150,()=>true,life=>{
    for(const car of life.cars){
      if(!car.way)continue;
      longest=Math.max(longest,car.stuck);
      const was=heading.get(car),before=lastYaw.get(car);
      if(before!==undefined)swing=Math.max(swing,Math.abs(Math.atan2(Math.sin(car.pose.yaw-before),Math.cos(car.pose.yaw-before))));
      if(was!==undefined&&Math.cos(was)>.9&&Math.cos(car.pose.yaw)<-.9)turned.add(car);
      if(Math.cos(car.pose.yaw)>.9||Math.cos(car.pose.yaw)<-.9)heading.set(car,car.pose.yaw);
      lastYaw.set(car,car.pose.yaw);
    }
  });
  assert.ok(turned.size>0,"no car turned round");
  assert.deepEqual({inSight:out.inSight.length,uncounted:out.uncounted.length},{inSight:0,uncounted:0});
  assert.ok(out.step<1,"a car moved "+out.step.toFixed(2)+" in one step");
  assert.ok(swing<.1,"a car swung "+swing.toFixed(2)+" rad in one step");
  assert.ok(longest<50,"a car stood "+longest.toFixed(1)+" s");
});

test("where the map ends in sight of a machine, cars take another way instead of standing at the edge",()=>{
  const machine={x:-434.5,z:-192.4},seen=(x,z)=>Math.hypot(x-machine.x,z-machine.z)<SIGHT_M*area.scale;
  const life=cityLife(graph,{scale:area.scale,seed:2,radius:160*area.scale,unseen:(x,z)=>!seen(x,z)});
  life.focusOn([machine]);
  let longest=0,where=null;
  watch(life,200,seen,life=>{
    for(const car of life.cars){
      const atEnd=car.way&&!car.plan.length&&car.s+car.length/2>=car.way.length-1e-6;
      if(atEnd&&car.stuck>longest){longest=car.stuck;where=[+car.pose.x.toFixed(1),+car.pose.z.toFixed(1)];}
    }
  });
  assert.ok(longest<40,"a car stood "+longest.toFixed(1)+" s at the end of the map at "+where);
});

test("a machine standing on the zebra beyond a junction keeps cars out of the box and lets the rest go by",()=>{
  const machine={x:-339.6,z:-42.9},seen=(x,z)=>Math.hypot(x-machine.x,z-machine.z)<SIGHT_M*area.scale,near=30*area.scale;
  const life=cityLife(graph,{scale:area.scale,seed:1,radius:160*area.scale,unseen:(x,z)=>!seen(x,z)});
  life.focusOn([machine]);
  life.share([{x:machine.x,y:0,z:machine.z,yaw:-Math.PI/2}]);
  const segment=(p,a,b)=>{const dx=b[0]-a[0],dz=b[1]-a[1],t=Math.max(0,Math.min(1,((p.x-a[0])*dx+(p.z-a[1])*dz)/(dx*dx+dz*dz||1)));return Math.hypot(a[0]+dx*t-p.x,a[1]+dz*t-p.z);};
  const crosses=way=>way.points.slice(1).some((b,k)=>segment(machine,way.points[k],b)<(way.edge.width??0)/2);
  const degree=new Map();
  for(const e of graph.edges)if(LIFE_CLASSES.car.has(e.class))for(const n of [e.from,e.to])degree.set(n,(degree.get(n)??0)+1);
  const junctions=graph.nodes.filter(n=>degree.get(n.id)>=3&&Math.hypot(n.x-machine.x,n.z-machine.z)<near);
  const boxed=new Map(),locked=[];
  let inBox=0;
  watch(life,300,seen,life=>{
    for(const car of life.cars){
      if(!car.way||Math.hypot(car.pose.x-machine.x,car.pose.z-machine.z)>near)continue;
      const inside=car.stopped&&junctions.some(n=>Math.hypot(car.pose.x-n.x,car.pose.z-n.z)<6*area.scale);
      boxed.set(car,inside?(boxed.get(car)??0)+1/30:0);
      inBox=Math.max(inBox,boxed.get(car));
    }
  });
  for(const car of life.cars)if(car.way&&car.stuck>60&&Math.hypot(car.pose.x-machine.x,car.pose.z-machine.z)<near&&![car.way,...car.plan].some(crosses))locked.push(car.kind+" at "+car.pose.x.toFixed(1)+","+car.pose.z.toFixed(1));
  assert.ok(inBox<10,"a car stood "+inBox.toFixed(1)+" s inside a junction box");
  assert.deepEqual(locked,[],"cars that need not cross the machine's zebra stood more than 60 s");
});
