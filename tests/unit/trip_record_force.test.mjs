import test from "node:test";
import assert from "node:assert/strict";
import {roverWorld,recordRovers} from "../../scripts/trip_record.js";
import {manifest,roverSource,chicago,chicagoPlace} from "./trip_fixtures.mjs";

const run=options=>recordRovers(roverWorld({layer:chicago,manifest,seed:3,rovers:3,source:roverSource}),{seed:3,seconds:1500,place:chicagoPlace,drain:900,...options});
const base=run({});
const priced=d=>d.candidates.filter(c=>c.value!==null).map(c=>c.vehicle);
const target=base.decisions.find(d=>d.outcome&&priced(d).length>=2);

test("one order can be given to another priced rover while every earlier decision stays as it was",()=>{
  assert.ok(target,"no order had two priced rovers");
  const other=priced(target).find(id=>id!==target.machine.id);
  const forced=run({pick:order=>order.id===target.id?other:null,stopAfter:target.id});
  const at=base.decisions.indexOf(target);
  const row=forced.decisions.find(d=>d.id===target.id);
  assert.equal(row.machine.id,other);
  assert.equal(row.choice.forced,true);
  assert.ok(row.outcome);
  assert.equal(JSON.stringify(forced.decisions.slice(0,at).map(d=>({...d,outcome:null,status:null,route:null}))),JSON.stringify(base.decisions.slice(0,at).map(d=>({...d,outcome:null,status:null,route:null}))));
  assert.equal(forced.meta.stoppedAfter,target.id);
});

test("a run that stops after an order closes gives that order the same outcome as the full run",()=>{
  const stopped=run({stopAfter:target.id});
  const row=stopped.decisions.find(d=>d.id===target.id);
  assert.deepEqual(row.outcome,target.outcome);
  assert.ok(stopped.meta.stoppedAt<base.meta.seconds+base.meta.drained);
  assert.equal(run({pick:()=>"nobody"}).decisions.length,base.decisions.length);
});

test("one order can be sent along another of the routes it was offered, and the row says which",()=>{
  const offered=base.decisions.find(d=>d.outcome&&d.route.alternatives.length>=1);
  assert.ok(offered,"no order had a second route");
  const world=roverWorld({layer:chicago,manifest,seed:3,rovers:3,source:roverSource,routePick:(id,question)=>id===offered.id?question.options.length-1:null});
  const forced=recordRovers(world,{seed:3,seconds:1500,place:chicagoPlace,drain:900,stopAfter:offered.id});
  const row=forced.decisions.find(d=>d.id===offered.id);
  assert.equal(row.route.chosen,offered.route.alternatives.length);
  assert.notEqual(row.outcome.distance,offered.outcome.distance);
  const at=base.decisions.indexOf(offered);
  assert.equal(JSON.stringify(forced.decisions.slice(0,at).map(d=>d.machine)),JSON.stringify(base.decisions.slice(0,at).map(d=>d.machine)));
});
