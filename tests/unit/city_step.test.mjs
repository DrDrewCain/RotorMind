import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {cityArea,streetGraph} from "../../scripts/city_layer.js";
import {cityLife,LIFE_CLASSES} from "../../scripts/city_life.js";

const area=cityArea(JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url)))),0);
const graph=streetGraph(area),scale=area.scale,DT=1/30;

function gapTo(points,x,z){
  return Math.min(...points.slice(1).map((b,k)=>{
    const a=points[k],dx=b[0]-a[0],dz=b[1]-a[1],t=Math.max(0,Math.min(1,((x-a[0])*dx+(z-a[1])*dz)/(dx*dx+dz*dz||1)));
    return Math.hypot(a[0]+dx*t-x,a[1]+dz*t-z);
  }));
}

function zebraNear(x,z){
  const e=graph.edges.filter(e=>e.class==="crossing").reduce((best,e)=>gapTo(e.points,x,z)<gapTo(best.points,x,z)?e:best);
  return {from:e.from,to:e.to,points:e.points};
}

function junctionsNear(x,z,reach){
  const degree=new Map();
  for(const e of graph.edges)if(LIFE_CLASSES.car.has(e.class))for(const n of [e.from,e.to])degree.set(n,(degree.get(n)??0)+1);
  return graph.nodes.filter(n=>degree.get(n.id)>=3&&Math.hypot(n.x-x,n.z-z)<reach);
}

function laneOf(points,step){
  const out=[];
  for(let k=1;k<points.length;k++){
    const a=points[k-1],b=points[k],n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/step));
    for(let i=k>1?1:0;i<=n;i++)out.push([a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n]);
  }
  return out;
}

function bodyGap(car,x,z){
  const dx=x-car.pose.x,dz=z-car.pose.z,cs=Math.cos(car.pose.yaw),sn=Math.sin(car.pose.yaw);
  return Math.hypot(Math.max(0,Math.abs(dx*cs+dz*sn)-car.length/2),Math.max(0,Math.abs(-dx*sn+dz*cs)-car.half));
}

test("a machine at the kerb is told to wait while a car already in the junction will sweep its lane before the machine is across, and only then",()=>{
  const spot={x:-339.6,z:-42.9},zebra=zebraNear(spot.x,spot.z),boxes=junctionsNear(spot.x,spot.z,30*scale);
  const r=.28*scale,lane=laneOf(zebra.points,.125*scale),length=lane.slice(1).reduce((t,p,k)=>t+Math.hypot(p[0]-lane[k][0],p[1]-lane[k][1]),0),need=length/(.7*scale);
  for(const seed of [1,2,3]){
    const life=cityLife(graph,{scale,seed});
    life.focusOn([spot]);
    const answers=[],swept=new Map();
    for(let t=0;t<300;t+=DT){
      life.step(DT);
      const inBox=life.cars.filter(c=>c.way&&boxes.some(n=>Math.hypot(c.pose.x-n.x,c.pose.z-n.z)<6*scale));
      answers.push({at:life.time,yes:life.mayStep(zebra.from,lane,[],r,need,null),inBox});
      for(const c of life.cars)if(c.way&&lane.some(([x,z])=>bodyGap(c,x,z)<r)){if(!swept.has(c))swept.set(c,[]);swept.get(c).push(life.time);}
    }
    const wrong=answers.filter(a=>a.yes&&a.inBox.some(c=>(swept.get(c)??[]).some(s=>s>=a.at&&s<=a.at+need))).map(a=>a.at.toFixed(1));
    assert.ok(answers.some(a=>!a.yes),"seed "+seed+": never told to wait");
    assert.deepEqual(wrong.slice(0,5),[],"seed "+seed+": told to go while a car in the junction was about to cross its lane");
  }
});

test("a machine follows another onto a zebra only if the far side has room for both",()=>{
  const spot={x:-339.6,z:-42.9},zebra=zebraNear(spot.x,spot.z),r=.28*scale,lane=laneOf(zebra.points,.125*scale);
  const end=lane.at(-1),before=lane.at(-2),ux=(end[0]-before[0])/Math.hypot(end[0]-before[0],end[1]-before[1]),uz=(end[1]-before[1])/Math.hypot(end[0]-before[0],end[1]-before[1]);
  const beyond=[0,1,2,3,4].map(k=>[end[0]+ux*k*r,end[1]+uz*k*r]);
  const life=cityLife(graph,{scale,seed:1});
  life.focusOn([spot]);
  const self={x:lane[0][0],y:0,z:lane[0][1],yaw:0},ahead={x:lane[Math.floor(lane.length/2)][0],y:0,z:lane[Math.floor(lane.length/2)][1],yaw:0},waiting={x:beyond[4][0],y:0,z:beyond[4][1],yaw:0};
  for(let t=0;t<60;t+=DT){
    life.step(DT);
    life.share([self]);
    const alone=life.mayStep(zebra.from,lane,beyond,r,9,self);
    life.share([self,waiting]);
    assert.equal(life.mayStep(zebra.from,lane,beyond,r,9,self),alone,"someone on the far side matters only when following");
    life.share([self,ahead]);
    const room=beyond.every(([x,z])=>!life.bodyAt(x,z,r)&&!life.personAt(x,z,r));
    assert.equal(life.mayStep(zebra.from,lane,beyond,r,9,self),alone&&room,"a machine ahead is followed exactly when the far side has room");
    life.share([self,ahead,waiting]);
    assert.equal(life.mayStep(zebra.from,lane,beyond,r,9,self),false,"followed a machine onto the zebra with no room for both beyond it");
  }
});

test("no car drives into the junction while someone stands on the zebra beyond it, even out of the car's own lane",()=>{
  const spot={x:-339.6,z:-42.9},zebra=zebraNear(spot.x,spot.z),lane=laneOf(zebra.points,.125*scale);
  const side=lane[Math.round(lane.length*.62)],guest={x:side[0],y:0,z:side[1],yaw:0};
  for(const seed of [1,2]){
    const life=cityLife(graph,{scale,seed});
    life.focusOn([spot]);
    life.share([guest]);
    const over=new Set();
    for(let t=0;t<180;t+=DT){
      life.step(DT);
      if(t<5)continue;
      for(const c of life.cars)if(c.way&&lane.some(([x,z])=>bodyGap(c,x,z)<1e-9))over.add(c);
    }
    assert.equal(over.size,0,"seed "+seed+": "+over.size+" cars drove over the zebra while someone stood on it");
  }
});
