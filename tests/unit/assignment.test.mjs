import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as assignment from "../../scripts/assignment.js";
import {formation} from "../../scripts/flight.js";

const distance = (a,b) => Math.hypot(a.x-b.x,a.z-b.z);
function assign(poses,points,fixed=-1){
  const costs=poses.map(p=>points.map(q=>distance(p,q)));
  const memo=new Map();
  function solve(i,used){
    if(i===poses.length)return {cost:0,targets:[]};
    if(memo.has(used))return memo.get(used);
    let best;
    for(let j=0;j<points.length;j++){
      if((used & (1<<j)) || (i===fixed)!==(j===fixed))continue;
      const next=solve(i+1,used | (1<<j));
      const cost=costs[i][j]+next.cost;
      if(!best||cost<best.cost)best={cost,targets:[points[j],...next.targets]};
    }
    memo.set(used,best);
    return best;
  }
  return solve(0,0).targets;
}
const today=assign;

function generator(seed){
  let state=seed>>>0;
  const random=()=>{
    state=(state+0x6D2B79F5)>>>0;
    let t=Math.imul(state^(state>>>15),state|1);
    t^=t+Math.imul(t^(t>>>7),t|61);
    return ((t^(t>>>14))>>>0)/4294967296;
  };
  return {random,pick:n=>Math.floor(random()*n)};
}

const open={site:{extent:[-60,60,-60,60]},height:()=>0,safe:()=>true};
const ring=(anchor,count,angle,spread)=>formation(open,{...anchor,y:3},Math.max(count,2),angle,spread).slice(0,count);
const layouts={
  grid:({pick},n,m)=>({poses:Array.from({length:n},()=>({x:pick(4),z:pick(4)})),points:Array.from({length:m},()=>({x:pick(4),z:pick(4)}))}),
  ring:({pick,random},n,m)=>({poses:ring({x:pick(5),z:pick(5)},n,pick(8)*Math.PI/4,2.5),points:ring({x:pick(5)+(random()<.5?0:6),z:pick(5)},m,pick(8)*Math.PI/4,random()<.5?2.5:3.5)}),
  fleet:({pick,random},n,m)=>({poses:ring({x:pick(5),z:pick(5)},n,0,2.5),points:ring({x:pick(30)-15,z:pick(30)-15},m,pick(9)*.74,random()<.5?2.5:3.5)}),
  moved:({pick},n,m)=>{const to={x:pick(6),z:pick(6)};return {poses:ring(to,n,pick(9)*.74,3.5),points:ring(to,m,pick(9)*.74,2.5)};},
  random:({random},n,m)=>({poses:Array.from({length:n},()=>({x:random()*40,z:random()*40})),points:Array.from({length:m},()=>({x:random()*40,z:random()*40}))}),
};
const fleetSized=new Set(["fleet","moved"]);

function cases(kind,count,seed){
  const draw=generator(seed),out=[];
  for(let k=0;k<count;k++){
    const n=fleetSized.has(kind)?[1,3,6][draw.pick(3)]:1+draw.pick(8);
    const m=n+(draw.random()<.6?0:draw.pick(9-n));
    const fixed=draw.random()<.5?-1:(draw.random()<.7?0:draw.pick(n));
    out.push({...layouts[kind](draw,n,m),fixed});
  }
  return out;
}

const indices=(points,chosen)=>chosen.map(p=>points.indexOf(p));
const folded=(poses,points,chosen)=>indices(points,chosen).reduceRight((sum,j,i)=>distance(poses[i],points[j])+sum,0);

function bruteForce(poses,points,fixed){
  let best=Infinity,optimal=0;
  const used=new Set(),walk=(i,sum)=>{
    if(i===poses.length){
      if(sum<best-1e-9){best=sum;optimal=1;}
      else if(Math.abs(sum-best)<=1e-9)optimal++;
      return;
    }
    for(let j=0;j<points.length;j++){
      if(used.has(j)||(i===fixed)!==(j===fixed))continue;
      used.add(j);walk(i+1,sum+distance(poses[i],points[j]));used.delete(j);
    }
  };
  walk(0,0);
  return {best,optimal};
}

test("the copy of today's assign is the code in flight.js",()=>{
  const flight=readFileSync(new URL("../../scripts/flight.js",import.meta.url),"utf8");
  assert.ok(flight.includes(today.toString()));
  assert.ok(flight.includes("const distance = (a,b) => Math.hypot(a.x-b.x,a.z-b.z);"));
});

test("assign gives today's answer on 15,000 random cases of up to 8 drones, many of them tied",()=>{
  for(const [k,kind] of Object.keys(layouts).entries()){
    for(const {poses,points,fixed} of cases(kind,3000,101+k)){
      assert.deepEqual(indices(points,assignment.assign(poses,points,fixed)),indices(points,today(poses,points,fixed)),kind);
    }
  }
});

test("fastAssign costs what today's costs on the same cases and agrees on every formation layout of 1, 3 and 6 drones",t=>{
  const differ={};
  for(const [k,kind] of Object.keys(layouts).entries()){
    differ[kind]=0;
    for(const {poses,points,fixed} of cases(kind,3000,101+k)){
      const fast=assignment.fastAssign(poses,points,fixed),old=today(poses,points,fixed);
      assert.ok(Math.abs(folded(poses,points,fast)-folded(poses,points,old))<=1e-9,kind);
      if(indices(points,fast).join()!==indices(points,old).join())differ[kind]++;
    }
  }
  t.diagnostic("fastAssign differs from today's, at equal cost, in "+JSON.stringify(differ)+" of 3000 cases each");
  assert.equal(differ.fleet,0);
  assert.equal(differ.moved,0);
  assert.equal(differ.random,0);
  assert.ok(differ.grid<=30&&differ.ring<=10);
});

test("both reach the brute-force minimum, and many of these cases have more than one optimal answer",t=>{
  const tied={},total={};
  for(const [k,kind] of Object.keys(layouts).entries()){
    tied[kind]=total[kind]=0;
    for(const {poses,points,fixed} of cases(kind,300,7+k).filter(c=>c.points.length<=7)){
      const {best,optimal}=bruteForce(poses,points,fixed);
      for(const solver of [assignment.assign,assignment.fastAssign]){
        assert.ok(Math.abs(folded(poses,points,solver(poses,points,fixed))-best)<=1e-9,kind);
      }
      total[kind]++;
      if(optimal>1)tied[kind]++;
    }
  }
  t.diagnostic("cases with more than one optimal answer "+JSON.stringify(tied)+" of "+JSON.stringify(total));
  assert.ok(tied.grid*3>=total.grid);
});

test("fastAssign costs what today's costs at 10 and 12 drones",()=>{
  const draw=generator(5);
  for(const n of [10,12])for(let k=0;k<20;k++){
    const {poses,points}=layouts.grid(draw,n,n+draw.pick(3));
    assert.ok(Math.abs(folded(poses,points,assignment.fastAssign(poses,points,0))-folded(poses,points,today(poses,points,0)))<=1e-9);
  }
});

test("each drone gets one of the caller's own points, the fixed drone its own, and spare points stay unused",()=>{
  const poses=[{x:0,z:0},{x:5,z:0},{x:10,z:0}],points=[{x:9,z:1},{x:1,z:1},{x:5,z:1},{x:20,z:20}];
  for(const solver of [assignment.assign,assignment.fastAssign]){
    const chosen=solver(poses,points);
    assert.deepEqual(chosen,[points[1],points[2],points[0]]);
    assert.ok(chosen.every(p=>points.includes(p)));
    assert.deepEqual(solver(poses,points,0),[points[0],points[1],points[2]]);
    assert.deepEqual(solver(poses,points,3),[points[1],points[2],points[0]]);
    assert.deepEqual(solver(poses,points,9),[points[1],points[2],points[0]]);
    assert.deepEqual(solver([],points),[]);
  }
});

test("fewer points than drones is a named error, where today's code fails on an undefined value",()=>{
  const poses=[{x:0,z:0},{x:1,z:0},{x:2,z:0}],points=[{x:0,z:1},{x:1,z:1}];
  for(const solver of [assignment.assign,assignment.fastAssign]){
    assert.throws(()=>solver(poses,points),RangeError);
    assert.throws(()=>solver(poses,points,2),RangeError);
  }
  assert.throws(()=>today(poses,points),TypeError);
});

test("an infinite or missing distance is avoided while a finite pairing exists",()=>{
  const far={x:Infinity,z:0},lost={x:Number.NaN,z:0},points=[{x:0,z:0},{x:1,z:0},{x:2,z:0}];
  for(const poses of [[{x:0,z:0},far,{x:2,z:0}],[{x:0,z:0},lost,{x:2,z:0}]]){
    assert.deepEqual(indices(points,assignment.assign(poses,points)),indices(points,today(poses,points)));
    const fast=indices(points,assignment.fastAssign(poses,points));
    assert.equal(fast[0],0);
    assert.equal(fast[2],2);
  }
  const wall=[{x:0,z:0},{x:1,z:0}],spots=[{x:0,z:0},{x:Infinity,z:0},{x:1,z:0}];
  assert.deepEqual(indices(spots,assignment.fastAssign(wall,spots)),[0,2]);
});

test("24 and 60 drones finish quickly",t=>{
  const draw=generator(24);
  for(const n of [24,60]){
    const {poses,points}=layouts.random(draw,n,n);
    const started=performance.now(),chosen=assignment.assign(poses,points,0),took=performance.now()-started;
    t.diagnostic(n+" drones: "+took.toFixed(1)+" ms");
    assert.equal(new Set(chosen).size,n);
    assert.equal(chosen[0],points[0]);
    assert.ok(folded(poses,points,chosen)<=folded(poses,points,points)+1e-9);
    assert.ok(took<5000);
  }
});
