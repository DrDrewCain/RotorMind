import test from "node:test";
import assert from "node:assert/strict";
import {heightGrid,searchPath,pathCost,overTheTop} from "../../scripts/drone_paths.js";

const prices={metresPerUnit:1,level:{speed:15,watts:400},up:{speed:5,watts:700},down:{speed:4,watts:380}};
const tower=(x,z)=>Math.abs(x-50)<=10&&Math.abs(z)<=10?50:0;
const wall=(x,z)=>Math.abs(x-50)<=5?50:0;
const space=height=>({height,ceiling:120,inside:(x,z)=>x>=-20&&x<=120&&Math.abs(z)<=60});

test("around a single tower the fastest path within the limits stays low, while flying over the top costs climbing and descending",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const grid=heightGrid(space(tower),{x0:-20,x1:120,z0:-60,z1:60},2);
  const fast=searchPath(grid,from,to,prices,"seconds",{levels:2,ceiling:120});
  const over=pathCost(overTheTop(from,to,52),prices);
  assert.ok(fast.path.every(p=>p.y<50),"the fastest path climbed over the tower");
  assert.ok(fast.cost.seconds<over.seconds/2,fast.cost.seconds+" against "+over.seconds);
  assert.ok(fast.cost.seconds>=100/15-1e-9);
  assert.ok(fast.expanded>0&&fast.ms>=0);
});

test("a wall across the whole map leaves only the way over, which costs what flying over the top costs",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const grid=heightGrid(space(wall),{x0:-20,x1:120,z0:-60,z1:60},2);
  const cheap=searchPath(grid,from,to,prices,"joules",{levels:2,ceiling:120});
  const over=pathCost(overTheTop(from,to,52),prices);
  assert.ok(Math.max(...cheap.path.map(p=>p.y))>=50);
  assert.ok(Math.abs(cheap.cost.joules-over.joules)/over.joules<.05,cheap.cost.joules+" against "+over.joules);
  for(const p of cheap.path)assert.ok(p.y>=grid.topAt(p.x,p.z)-1e-9);
});

test("a path is priced by climbing, cruising and descending at their own speeds and powers, in metres",()=>{
  const cost=pathCost([{x:0,y:0,z:0},{x:0,y:10,z:0},{x:30,y:10,z:0},{x:30,y:2,z:0}],{...prices,metresPerUnit:4});
  assert.ok(Math.abs(cost.seconds-(40/5+120/15+32/4))<1e-9);
  assert.ok(Math.abs(cost.joules-(700*8+400*8+380*8))<1e-9);
  assert.deepEqual([cost.climb,cost.cruise,cost.descent].map(Math.round),[40,120,32]);
});

import {flownCost,slicedSearch} from "../../scripts/drone_paths.js";

test("en route the path keeps above the floor and under the ceiling, and goes below the floor only straight up and down at its ends",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const grid=heightGrid({...space(tower),ceilingAt:()=>40},{x0:-20,x1:120,z0:-60,z1:60},2);
  const found=searchPath(grid,from,to,prices,"seconds",{levels:2,ceiling:120,floor:30});
  const p=found.path;
  for(let k=1;k<p.length;k++){
    const flat=Math.hypot(p[k].x-p[k-1].x,p[k].z-p[k-1].z)>1e-9;
    if(flat)assert.ok(p[k].y>=30&&p[k].y<=40,JSON.stringify([p[k-1],p[k]]));
    else assert.ok(Math.abs(p[k].x-p[k-1].x)<1e-9&&Math.abs(p[k].z-p[k-1].z)<1e-9);
  }
  assert.ok(p.every(q=>q.y<=40));
});

test("a wider distance to walls makes a gap between two buildings too narrow to fly through",()=>{
  const gap=(x,z)=>Math.abs(x-50)<=5&&Math.abs(z)>=4?60:0;
  const box={x0:-20,x1:120,z0:-60,z1:60},from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const narrow=searchPath(heightGrid(space(gap),box,1),from,to,prices,"seconds",{levels:2,ceiling:120});
  const wide=searchPath(heightGrid(space(gap),box,1,{wall:5}),from,to,prices,"seconds",{levels:2,ceiling:120});
  assert.ok(Math.max(...narrow.path.map(q=>q.y))<60);
  assert.ok(Math.max(...wide.path.map(q=>q.y))>=60);
});

test("flying a path brakes into each turn and speeds up out of it, at the given rates, and starts and ends each run at rest",()=>{
  const p={...prices,metresPerUnit:1};
  const straight=flownCost([{x:0,y:10,z:0},{x:300,y:10,z:0}],p,{speedUp:4,braking:5});
  assert.ok(Math.abs(straight.seconds-(300/15+15/(2*4)+15/(2*5)))<1e-9,String(straight.seconds));
  const corner=flownCost([{x:0,y:10,z:0},{x:150,y:10,z:0},{x:150,y:10,z:150}],p,{speedUp:4,braking:5});
  assert.ok(Math.abs(corner.seconds-(straight.seconds+15/(2*4)+15/(2*5)))<1e-9,String(corner.seconds));
  assert.equal(corner.turns,1);
  const gentle=flownCost([{x:0,y:10,z:0},{x:150,y:10,z:0},{x:300,y:10,z:30}],p,{speedUp:4,braking:5});
  assert.ok(gentle.seconds>Math.hypot(150,30)/15+150/15&&gentle.seconds<corner.seconds);
});

test("a search cut into slices finds the same path as one run",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0},box={x0:-20,x1:120,z0:-60,z1:60};
  const whole=searchPath(heightGrid(space(tower),box,2),from,to,prices,"seconds",{levels:2,ceiling:120});
  const sliced=slicedSearch(space(tower),box,2,from,to,prices,"seconds",{levels:2,ceiling:120,units:300});
  assert.deepEqual(sliced.path,whole.path);
  assert.ok(sliced.slices>1);
});

test("the ceiling over open ground is the allowed height, and near a tall building it is that height above the building's top",()=>{
  const roofAt=(x,z)=>Math.abs(x-100)<=10&&Math.abs(z)<=10?80:0;
  const view={height:()=>0,inside:()=>true,roofAt,ceilingRule:{allowed:30,radius:40,highest:200}};
  const grid=heightGrid(view,{x0:0,x1:200,z0:-100,z1:100},2);
  const at=(x,z)=>{const [i,j]=grid.cellOf(x,z);return grid.roof[j*grid.nx+i];};
  assert.equal(at(0,90),30);
  assert.equal(at(100,0),110);
  assert.equal(at(100,45),110);
  assert.equal(at(100,60),30);
});

test("with a wall distance, a street wider than twice that distance stays open even when it is narrower than two search cells",()=>{
  const street=(x,z)=>Math.abs(x-50)<=20&&Math.abs(z)>=7?60:0;
  const box={x0:-20,x1:120,z0:-60,z1:60},from={x:0,y:2,z:0},to={x:100,y:2,z:0};
  const found=searchPath(heightGrid(space(street),box,4,{wall:5}),from,to,prices,"seconds",{levels:2,ceiling:120});
  assert.ok(Math.max(...found.path.map(q=>q.y))<60,JSON.stringify(found.path));
  for(const q of found.path)if(Math.abs(q.x-50)<=20)assert.ok(Math.abs(q.z)<=2+1e-9,JSON.stringify(q));
});

test("with a floor, the short level legs from the pad to the grid and from the grid to the drop are flown at or above the floor too",()=>{
  const from={x:1,y:2,z:1.3},to={x:99,y:2,z:-.7};
  const grid=heightGrid(space(tower),{x0:-20,x1:120,z0:-60,z1:60},2);
  const found=searchPath(grid,from,to,prices,"seconds",{levels:2,ceiling:120,floor:30});
  const p=found.path;
  for(let k=1;k<p.length;k++)if(Math.hypot(p[k].x-p[k-1].x,p[k].z-p[k-1].z)>1e-9)assert.ok(p[k].y>=30&&p[k-1].y>=30,JSON.stringify([p[k-1],p[k]]));
});

test("a sliced search ends after the same number of steps on every run, set by a fixed amount of work per step and not by the clock",()=>{
  const from={x:0,y:2,z:0},to={x:100,y:2,z:0},box={x0:-20,x1:120,z0:-60,z1:60};
  const run=units=>slicedSearch(space(tower),box,2,from,to,prices,"seconds",{levels:2,ceiling:120,units});
  const a=run(500),b=run(500),c=run(250);
  assert.equal(a.slices,b.slices);
  assert.equal(a.units,b.units);
  assert.ok(a.slices>=Math.floor(a.units/(500+256))&&a.slices<=Math.ceil(a.units/500)+8,JSON.stringify([a.slices,a.units]));
  assert.ok(c.slices>a.slices);
  assert.deepEqual(c.path,a.path);
});

import {steppedLine} from "../../scripts/drone_paths.js";

const towers=(x,z)=>(Math.abs(x-40)<=5||Math.abs(x-260)<=5)&&Math.abs(z)<=5?100:0;
const ruled=(height,allowed=40)=>({height,inside:(x,z)=>x>=-20&&x<=320&&Math.abs(z)<=60,roofAt:(x,z,margin)=>{
  let h=0;
  for(const [a,b] of [[0,0],[-margin,-margin],[margin,-margin],[-margin,margin],[margin,margin]])h=Math.max(h,height(x+a,z+b));
  return h;
},ceilingRule:{allowed,radius:30,highest:200}});

test("the straight line over the roofs climbs over each tower and steps back down between them to stay under the ceiling",()=>{
  const from={x:0,y:2,z:0},to={x:300,y:2,z:0};
  const grid=heightGrid(ruled(towers),{x0:-20,x1:320,z0:-60,z1:60},2);
  const line=steppedLine(grid,from,to,{levels:2,floor:20,ceiling:200});
  const p=line.path;
  assert.ok(p.every(q=>Math.abs(q.z)<1e-9));
  for(let k=1;k<p.length;k++){
    const a=p[k-1],b=p[k];
    if(Math.hypot(b.x-a.x,b.z-a.z)<1e-9)continue;
    assert.equal(a.y,b.y);
    assert.ok(a.y>=20,JSON.stringify([a,b]));
    assert.ok(grid.topAlong(a,b)<=a.y+1e-9,JSON.stringify([a,b]));
    assert.ok(grid.roofAlong(a,b)>=a.y-1e-9,JSON.stringify([a,b]));
  }
  assert.ok(Math.max(...p.map(q=>q.y))>=100);
  assert.ok(p.slice(1).some((q,k)=>p[k].x<=150&&q.x>=150&&p[k].y===q.y&&q.y<=40),JSON.stringify(p));
});

test("the straight line over the roofs over low ground is a single level at the floor",()=>{
  const from={x:0,y:2,z:0},to={x:300,y:2,z:0};
  const grid=heightGrid(ruled(()=>0),{x0:-20,x1:320,z0:-60,z1:60},2);
  const line=steppedLine(grid,from,to,{levels:2,floor:20,ceiling:200});
  assert.deepEqual(line.path,[from,{x:0,y:20,z:0},{x:300,y:20,z:0},to]);
});

test("the straight line over the roofs climbs once to the level that clears everything up to where the ceiling forces it down, not roof by roof",()=>{
  const stairs=(x,z)=>Math.abs(z)<=5&&x>=40&&x<=160?Math.floor((x-40)/30)*15+30:0;
  const from={x:0,y:2,z:0},to={x:200,y:2,z:0};
  const grid=heightGrid(ruled(stairs,150),{x0:-20,x1:320,z0:-60,z1:60},2);
  const line=steppedLine(grid,from,to,{levels:2,floor:20,ceiling:200});
  const levels=line.path.slice(1,-1).map(q=>q.y);
  assert.deepEqual([...new Set(levels)].length,1,JSON.stringify(line.path));
});

test("over low ground the straight line flies at the floor itself, not at the next height step above it",()=>{
  const from={x:0,y:2,z:0},to={x:300,y:2,z:0};
  const grid=heightGrid(ruled(()=>0),{x0:-20,x1:320,z0:-60,z1:60},2);
  const line=steppedLine(grid,from,to,{levels:2,floor:21,ceiling:200});
  assert.deepEqual(line.path,[from,{x:0,y:21,z:0},{x:300,y:21,z:0},to]);
});

test("en route every level flight keeps the lift above the roofs below it, and only the climb and the descent at the pads come closer",()=>{
  const roofs=(x,z)=>Math.abs(z)<=10&&(Math.abs(x)<=10||Math.abs(x-100)<=10)?30:Math.abs(z)<=60&&Math.abs(x-50)<=8?20:0;
  const box={x0:-20,x1:120,z0:-60,z1:60},from={x:0,y:30.65,z:0},to={x:100,y:30.65,z:0};
  const plain=heightGrid(space(roofs),box,2),lifted=heightGrid(space(roofs),box,2,{lift:5});
  const options={levels:2,ceiling:120};
  const flights={fastest:searchPath(lifted,from,to,prices,"seconds",options).path,stepped:steppedLine(lifted,from,to,options).path};
  for(const [name,p] of Object.entries(flights)){
    assert.ok(p,name+" found no way");
    assert.deepEqual([p[0],p.at(-1)],[from,to]);
    assert.ok(Math.abs(p[1].x-from.x)<1e-9&&Math.abs(p[1].z-from.z)<1e-9&&p[1].y>=35,name+" left the pad before climbing clear: "+JSON.stringify(p.slice(0,2)));
    assert.ok(Math.abs(p.at(-2).x-to.x)<1e-9&&Math.abs(p.at(-2).z-to.z)<1e-9&&p.at(-2).y>=35,name+" reached the drop below the lift: "+JSON.stringify(p.slice(-2)));
    for(let k=1;k<p.length;k++){
      if(Math.hypot(p[k].x-p[k-1].x,p[k].z-p[k-1].z)<1e-9)continue;
      assert.ok(p[k].y>=plain.topAlong(p[k-1],p[k])+5-1e-9,name+" flew level within 5 of a roof: "+JSON.stringify([p[k-1],p[k]]));
    }
  }
});
