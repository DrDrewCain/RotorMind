import test from "node:test";
import assert from "node:assert/strict";
import {roofLift,pickLegs} from "../../scripts/drone_q0.js";

test("the lift over roofs is what the clearance asks for beyond the half unit the planner already keeps, in the city's own units",()=>{
  assert.equal(roofLift(5,4),.75);
  assert.equal(roofLift(2,4),0);
  assert.equal(roofLift(1,4),0);
  assert.equal(roofLift(5,2),2);
});

test("a run can be limited to named legs or leave named legs out, names split by a bar",()=>{
  const legs=["S1/0","S5/1","大家樂 Café de Coral/美聯物業 Midland Realty","S7/1"].map(name=>({name}));
  assert.deepEqual(pickLegs(legs,{}).map(l=>l.name),legs.map(l=>l.name));
  assert.deepEqual(pickLegs(legs,{skip:"S5/1|S7/1"}).map(l=>l.name),["S1/0","大家樂 Café de Coral/美聯物業 Midland Realty"]);
  assert.deepEqual(pickLegs(legs,{only:"大家樂 Café de Coral/美聯物業 Midland Realty|S7/1"}).map(l=>l.name),["大家樂 Café de Coral/美聯物業 Midland Realty","S7/1"]);
  assert.throws(()=>pickLegs(legs,{only:"S9/9"}),/S9\/9/);
});
