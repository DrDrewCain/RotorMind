import test from "node:test";
import assert from "node:assert/strict";
import {heightGrid,searchPath,flownCost,turnPath,speedSteps} from "../../scripts/drone_paths.js";
import {referenceGap} from "../../scripts/drone_q0.js";

const prices={metresPerUnit:1,level:{speed:15,watts:400},up:{speed:5,watts:700},down:{speed:4,watts:380}};
const limits={speedUp:4,braking:5};
const options={levels:2,ceiling:120,...limits};
const box={x0:-20,x1:120,z0:-70,z1:70},from={x:0,y:2,z:0},to={x:100,y:2,z:0};
const space=height=>({height,ceiling:120,inside:(x,z)=>x>=box.x0&&x<=box.x1&&z>=box.z0&&z<=box.z1});
const shapes={
  slalom:(x,z)=>{
    for(let k=0;k<7;k++){
      const at=20+10*k,gap=k%2?-5:5;
      if(Math.abs(x-at)<=1&&Math.abs(z)<=40&&Math.abs(z-gap)>2)return 60;
    }
    return 0;
  },
  lowWall:(x,z)=>Math.abs(x-50)<=1&&Math.abs(z)<=50?6:0,
  lowBlock:(x,z)=>Math.abs(x-50)<=10&&Math.abs(z)<=40?10:0,
  tower:(x,z)=>Math.abs(x-50)<=10&&Math.abs(z)<=10?50:0,
  open:()=>0
};
const flown=path=>flownCost(path,prices,limits).seconds;
const plainOf=grid=>searchPath(grid,from,to,prices,"seconds",{levels:2,ceiling:120});

test("pricing the flight while searching climbs before the first level run, not at a low wall halfway, and saves the two stops",()=>{
  const grid=heightGrid(space(shapes.lowWall),box,2);
  const plain=flown(plainOf(grid).path),turned=flown(turnPath(grid,from,to,prices,"seconds",options).path);
  const climbFirst=flown([from,{x:0,y:6,z:0},{x:100,y:6,z:0},to]);
  assert.ok(turned<=climbFirst+1e-9,turned+" against "+climbFirst);
  assert.ok(climbFirst<plain-5,climbFirst+" against "+plain);
});

test("on the same grid moves, the path found by pricing the flight never flies slower than the plain search's unsmoothed path",()=>{
  for(const [name,height] of Object.entries(shapes)){
    const grid=heightGrid(space(height),box,2);
    const plain=flown(plainOf(grid).raw),turned=flown(turnPath(grid,from,to,prices,"seconds",options).path);
    assert.ok(turned<=plain+1e-9,name+": "+turned+" against "+plain);
  }
});

test("a smoothed plain path can leave the eight grid headings and beat the turn-priced grid path round a tower, so the reference is only a bound",()=>{
  const grid=heightGrid(space(shapes.tower),box,2);
  const plain=flown(plainOf(grid).path),turned=flown(turnPath(grid,from,to,prices,"seconds",options).path);
  assert.ok(plain<turned&&turned<1.02*plain,turned+" against "+plain);
});

test("the price the search pays for its own unsmoothed path is a flight that can be flown, at most 10% slower than the best flight along it",()=>{
  for(const [name,height] of Object.entries(shapes)){
    const grid=heightGrid(space(height),box,2);
    const found=turnPath(grid,from,to,prices,"seconds",options),best=flown(found.raw);
    assert.ok(best<=found.searched+1e-9,name+": flown "+best+" above searched "+found.searched);
    assert.ok(found.searched<=1.1*best,name+": searched "+found.searched+" against flown "+best);
  }
});

test("the speeds the search may hold include rest, the 45 degree corner speed and top speed, and a straight cell can always reach the next one",()=>{
  const speeds=speedSteps(15,4,8);
  assert.deepEqual(speeds.map(v=>Math.round(v*v*10)/10),[0,32,64,96,112.5,128,160,192,225]);
  speeds.slice(1).forEach((v,k)=>assert.ok(v*v-speeds[k]**2<=2*4*8+1e-9,v+" after "+speeds[k]));
});

test("pricing the flight gives the same path and the same work on every run",()=>{
  const grid=heightGrid(space(shapes.slalom),box,2);
  const first=turnPath(grid,from,to,prices,"seconds",options),second=turnPath(grid,from,to,prices,"seconds",options);
  assert.deepEqual(second.path,first.path);
  assert.equal(second.expanded,first.expanded);
});

test("the gap to the reference is option 0's extra share over the better of the two, per leg, with its median and worst legs",()=>{
  const rows=[
    {name:"a",option0:{seconds:110,wh:22},reference:{seconds:100,wh:20}},
    {name:"b",option0:{seconds:100,wh:20},reference:{seconds:104,wh:21}},
    {name:"c",option0:{seconds:101,wh:20},reference:{seconds:100,wh:20}},
    {name:"d",option0:{seconds:90,wh:18},reference:null}
  ];
  const gap=referenceGap(rows,{worst:2});
  assert.equal(gap.legs,3);
  assert.deepEqual(gap.perLeg.map(l=>l.name),["a","b","c"]);
  assert.ok(Math.abs(gap.perLeg[0].seconds-.1)<1e-12&&gap.perLeg[1].seconds===0&&Math.abs(gap.perLeg[2].seconds-.01)<1e-12);
  assert.ok(Math.abs(gap.median.seconds-.01)<1e-12);
  assert.deepEqual(gap.worst.map(l=>l.name),["a","c"]);
  assert.equal(gap.referenceWorse,1);
  assert.ok(Math.abs(gap.total.seconds-(311-300)/300)<1e-12);
  assert.ok(Math.abs(gap.perLeg[0].wh-.1)<1e-12&&gap.perLeg[1].wh===0);
});
