import test from "node:test";
import assert from "node:assert/strict";
import {legOutcome,pickByMean} from "../../scripts/drone_wind_q0.js";

const power=({x,y,z})=>400+2*(x*x+z*z)+30*Math.max(0,y)+5*y*y;
const craft={power,cruise:15,climb:5,descent:4,topSpeed:23,speedUp:4,braking:5,metresPerUnit:1,step:1};
const low=[{x:0,y:0,z:0},{x:0,y:20,z:0},{x:500,y:20,z:0},{x:500,y:0,z:0}];
const high=[{x:0,y:0,z:0},{x:0,y:80,z:0},{x:500,y:80,z:0},{x:500,y:0,z:0}];
const tower=[{x:0,y:0,z:0},{x:0,y:150,z:0},{x:500,y:150,z:0},{x:500,y:0,z:0}];
const headwind=(y,extra=0)=>({x:-(2+y/20)-extra,y:0,z:0});
const model=extra=>({at:(air,x,y,z,t)=>headwind(y,extra(y,t)),mean:(air,x,y,z)=>headwind(y),gust:(air,x,y,z)=>2+y/10});

test("a route whose gusts pass the limit is refused for every side, and the mean-wind opponent takes the sheltered one",()=>{
  const models={mean:model(()=>0),p:model(()=>0),s:model(()=>0)};
  const out=legOutcome({candidates:[{name:"high",path:high},{name:"low",path:low},{name:"tower",path:tower}],calmPick:0,craft,air:{},models,limit:12,pickSeeds:["p"],scoreSeeds:["s"],every:10});
  assert.equal(out.refused,1);
  assert.equal(out.opponent,"low");
  assert.equal(out.calm,"high");
});

test("the chooser picks by its mean over the picking seeds, and hindsight takes the best route on each scoring seed",()=>{
  const lucky=y=>y>50?-6:0,unlucky=y=>y>50?3:0,far=path=>path.map(q=>({...q,x:q.x*6}));
  const models={mean:model(()=>0),p1:model(unlucky),p2:model(unlucky),s1:model(lucky)};
  const out=legOutcome({candidates:[{name:"high",path:far(high)},{name:"low",path:far(low)}],calmPick:0,craft,air:{},models,limit:100,pickSeeds:["p1","p2"],scoreSeeds:["s1"],every:10});
  assert.equal(out.chooser,"low");
  assert.ok(out.scores[0].hindsight.wh<out.scores[0].chooser.wh);
  assert.equal(pickByMean([3,1,2]),1);
});
