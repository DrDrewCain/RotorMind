import test from "node:test";
import assert from "node:assert/strict";
import {replay,summarize} from "../../scripts/evaluate_panorama.mjs";

const offer=(job,seconds)=>({type:"offer",job,t:1,machine:"D1",quote:{seconds,energy:10},raw:Array(14).fill(1)});
const view=job=>({type:"features",job,vector:Array(992).fill(0)});
const done=(job,seconds)=>({type:"deliver",job,outcome:{seconds,energy:8}});
const trial=()=>({
  city:"Chicago",site:"Chicago",format:3,scale:.25,seed:1,goal:1,model:{experts:101},
  live:{lessons:3,saved:3},vision:{digest:"a".repeat(64),target:"quoteResidual",lessons:2,paired:1,vision:0,baseline:0},
  messages:[offer("a",100),view("a"),done("a",80),
    offer("dropped",300),view("dropped"),{type:"drop",job:"dropped"},
    offer("b",70),view("b"),offer("missed",120),done("missed",15),done("b",50)]
});

test("overlapping deliveries cannot change an already issued prediction",()=>{
  assert.equal(replay(trial()).extrapolation,"unbounded");
  const guarded=trial();
  guarded.vision.extrapolation="bounded";
  assert.equal(replay(guarded).extrapolation,"bounded");
  const {rows,delivered,featured}=replay(trial());
  assert.equal(delivered,3);
  assert.equal(featured,2);
  const result=summarize(rows);
  assert.equal(result.pairs,1);
  assert.equal(result.seconds.withinTenPercent.quote,0);
  assert.equal(result.seconds.withinTenPercent.adaptiveVision,1);
  assert.equal(result.seconds.adjustedPlanner.mae,0);
  assert.equal(result.seconds.visionResidual.mae,0);
  assert.equal(result.seconds.vision.mae,30);
  assert.equal(result.seconds.addingVisionToResidual.ties,1);
  assert.equal(result.seconds.versusPlanner.wins,1);
  assert.equal(result.seconds.versusPlanner.withoutLargestChange,null);
});

test("reject partial runs, mismatched metrics, duplicate reads and corrupt inputs",()=>{
  for(const mutate of [
    t=>t.goal++,t=>t.vision.vision++,t=>t.vision.extrapolation="unknown",t=>t.vision.calibration="unknown",t=>t.messages[1].vector.pop(),
    t=>t.messages[1].vector[0]=NaN,t=>t.messages.splice(1,0,view("a")),
    t=>t.messages.push(done("unknown",12)),t=>t.live.saved--,t=>t.format=2,t=>t.messages[0].raw.pop()
  ]){
    const t=trial();
    mutate(t);
    assert.throws(()=>replay(t));
  }
});
