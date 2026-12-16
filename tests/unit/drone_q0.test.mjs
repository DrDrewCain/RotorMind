import test from "node:test";
import assert from "node:assert/strict";
import {roofLift} from "../../scripts/drone_q0.js";

test("the lift over roofs is what the clearance asks for beyond the half unit the planner already keeps, in the city's own units",()=>{
  assert.equal(roofLift(5,4),.75);
  assert.equal(roofLift(2,4),0);
  assert.equal(roofLift(1,4),0);
  assert.equal(roofLift(5,2),2);
});
