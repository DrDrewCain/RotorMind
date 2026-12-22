import test from "node:test";
import assert from "node:assert/strict";
import {clearWays} from "../../scripts/flight.js";

const frames=60;
const line=(from,to)=>Float64Array.from({length:(frames+1)*7},(_,n)=>{
  const part=Math.floor(n/7)/frames,axis=n%7;
  return axis<3?from[axis]+(to[axis]-from[axis])*part:0;
});
const still=at=>line(at,at);
const none=()=>false;
const west=[-20,10,0],east=[20,10,0],middle=[0,10,0],apart=[0,10,30];

test("a low drone flies on to its charger while the others stop clear of its way",()=>{
  const way=line(west,east);
  assert.deepEqual(clearWays([way,null],{prefix:[still(west),still(apart)],frames},none),[way,null]);
});

test("a low drone stops with the others when one of them stops on its way",()=>{
  assert.deepEqual(clearWays([line(west,east),null],{prefix:[still(west),still(middle)],frames},none),[null,null]);
});

test("of two low drones whose ways meet, the first flies on and the second stops",()=>{
  const first=line(west,east),second=line([0,10,-20],[0,10,20]);
  assert.deepEqual(clearWays([first,second],{prefix:[still(west),still([0,10,-20])],frames},none),[first,null]);
});

test("a drone that must come down keeps its way, and a low drone gives way to it",()=>{
  const down=line(middle,[0,0,0]),way=line([-20,5,0],[20,5,0]);
  assert.deepEqual(clearWays([way,down],{prefix:[still([-20,5,0]),still(middle)],frames},k=>k===1),[null,down]);
});
