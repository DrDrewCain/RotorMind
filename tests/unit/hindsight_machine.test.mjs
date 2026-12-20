import test from "node:test";
import assert from "node:assert/strict";
import {gaps,measured} from "../../scripts/hindsight_machine.js";

test("the hindsight gap takes the best rover for each order and each measure separately, as a share of the planner's total",()=>{
  const r=(seconds,energy,late)=>({seconds,energy,late});
  const orders=[
    {base:r(100,10,0),options:[r(100,10,0),r(80,12,0),null]},
    {base:r(200,20,50),options:[r(200,20,50),r(220,15,0)]},
    {base:r(50,5,0),options:[r(50,5,0)]}];
  const g=gaps(orders);
  assert.equal(g.orders,3);
  assert.equal(g.withChoice,2);
  assert.ok(Math.abs(g.seconds-20/350)<1e-12);
  assert.ok(Math.abs(g.energy-5/35)<1e-12);
  assert.equal(g.late,1);
});

test("an order counts only when it was delivered, and its lateness is measured from its due time",()=>{
  const d={at:100,machine:{id:"R2"},order:{due:150},outcome:{delivered:true,seconds:80,energy:3}};
  assert.deepEqual(measured(d),{vehicle:"R2",seconds:80,energy:3,finished:180,late:30});
  assert.equal(measured({...d,outcome:{delivered:false}}),null);
});
