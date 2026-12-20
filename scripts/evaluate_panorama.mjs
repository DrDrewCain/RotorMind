// Replay intercepted learner events in arrival order. Each trace starts with
// an empty learner. No access to future labels, even between overlapping trips.
import assert from "node:assert/strict";
import {readFileSync,readdirSync} from "node:fs";
import {join,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {gunzipSync} from "node:zlib";
import {createLiveLearner,withUsualMiss} from "./live_learner.js";
import {plannerNumber} from "./stated_number.js";
import {modelName} from "./machine_model.js";
import {CONTROL_HEAD,PANORAMA_HEAD,WIDTH,pairedErrors} from "./panorama.js";

const correction={target:"quoteResidual"};
const adaptive={...correction,extrapolation:"bounded",calibration:"median8"};
const route={...adaptive,calibration:"route-v2"};
const local={...adaptive,calibration:"route-v3"};
const heads={localVision:local,localHidden:local,routeVision:route,routeHidden:route,adaptiveVision:adaptive,adaptiveHidden:adaptive,hidden:{},vision:{},hiddenResidual:correction,visionResidual:correction,factsResidual:correction};
const mean=values=>values.reduce((sum,v)=>sum+v,0)/values.length;
const valid=pair=>Number.isFinite(pair?.seconds)&&Number.isFinite(pair?.energy);

export function replay(trace){
  const {format,city,seed,site,layout,model,vision,live,messages,goal}=trace;
  assert.equal(format,3);
  assert.equal(vision.target,'quoteResidual');
  // Earlier traces used unbounded ridge projections. Keep their original
  // predictions reproducible, and compare both camera arms under one rule.
  const {extrapolation="unbounded"}=vision;
  assert.ok(["unbounded","bounded"].includes(extrapolation),"Unknown extrapolation rule");
  const {calibration="none"}=vision;
  assert.ok(["none","median8","route-v2","route-v3"].includes(calibration),"Unknown calibration");
  const paired={...correction,extrapolation};
  assert.match(vision.digest,/^[a-f0-9]{64}$/);
  assert.ok(Number.isFinite(trace.scale)&&trace.scale>0);
  assert.equal(city,site);
  assert.equal(model.experts,101);
  assert.equal(live.lessons,live.saved);
  assert.ok(!live.failed&&!live.unkept&&Number.isInteger(seed));
  assert.ok(goal>0&&vision.paired>=goal,"Incomplete trial");
  const learner=createLiveLearner({heads:{...heads,hiddenResidual:paired,visionResidual:paired},quote:{}});
  const jobs=new Map(), rows=[];
  let offers=0,delivered=0,featured=0,usual;
  for(const m of messages){
    const job=m.job;
    assert.equal(typeof job,"string");
    switch(m.type){
      case "offer":
        assert.ok(Number.isFinite(m.t)&&typeof m.machine==="string"&&valid(m.quote));
        assert.ok(learner.offer({...m,kind:"drone",inputs:{}}),"Invalid or duplicate offer");
        // Lock the planner correction at assignment, before any other
        // outstanding deliveries finish. This also covers its cold start.
        assert.ok(Array.isArray(m.raw)&&m.raw.length===14&&m.raw.every(Number.isFinite),"Invalid offer facts");
        jobs.set(job,{hasView:false,planner:plannerNumber(m.quote,usual),facts:m.raw});
        offers++;
        break;
      case "features":{
        const entry=jobs.get(job);
        assert.ok(entry&&!entry.hasView,"Missing offer or duplicate view");
        assert.ok(Array.isArray(m.vector)&&m.vector.length===896+WIDTH&&m.vector.every(Number.isFinite),"Invalid MoE or panorama features");
        entry.hasView=true;
        const hidden=m.vector.slice(0,896);
        for(const name of Object.keys(heads)){
          const input=name==="factsResidual"?entry.facts:(name.startsWith("vision")||name==="adaptiveVision"||name==="routeVision"||name==="localVision")?m.vector:hidden;
          learner.hear(job,name,input);
        }
        break;
      }
      case "deliver":{
        assert.ok(valid(m.outcome));
        const scored=learner.deliver(job,{outcome:m.outcome,teaches:true});
        assert.ok(scored,"Unexpected delivery");
        delivered++;
        const {hasView,planner}=jobs.get(job);
        if(hasView)featured++;
        jobs.delete(job);
        const {error}=scored;
        usual=withUsualMiss(error.quote,usual).usual;
        error.adjustedPlanner={seconds:planner.seconds-m.outcome.seconds,energy:planner.energy-m.outcome.energy};
        if(Object.keys(heads).every(key=>error[key]===null))break;
        assert.ok(Object.keys(heads).every(key=>valid(error[key])),"Unpaired prediction");
        rows.push({job,error,outcome:m.outcome});
        break;
      }
      case "drop": learner.drop(job);jobs.delete(job);break;
      default: throw Error("Unknown learner event");
    }
  }
  // The browser dashboard covers a rolling window. Reproduce it before
  // aggregating *all* paired deliveries from this trace.
  const [visionKey,controlKey]={
    none:["visionResidual","hiddenResidual"],median8:["adaptiveVision","adaptiveHidden"],
    "route-v2":["routeVision","routeHidden"],"route-v3":["localVision","localHidden"]
  }[calibration];
  const recent=learner.kind("drone").recent.map(({t,error})=>({t,error:{
    [PANORAMA_HEAD]:error[visionKey],
    [CONTROL_HEAD]:error[controlKey]
  }}));
  const check=pairedErrors(recent);
  assert.equal(featured,vision.lessons);
  assert.equal(check.paired,vision.paired);
  for(const key of ["vision","baseline"])assert.ok(Math.abs(check[key]-vision[key])<1e-5,"Browser/replay mismatch: "+key);
  return {city,seed,layout,deadlineScale:trace.scale,digest:vision.digest,extrapolation,calibration,
    offers,delivered,featured,frames:vision.frames,skipped:vision.skipped,failed:vision.failed,rows};
}

function statistics(values){
  const sorted=values.toSorted((a,b)=>a-b),half=Math.floor(sorted.length/2);
  return {mae:mean(values),median:(sorted[half]+sorted[sorted.length-1-half])/2,p90:sorted[Math.ceil(.9*sorted.length)-1]};
}

function compare(rows,key){
  const values=Object.fromEntries(["quote","adjustedPlanner",...Object.keys(heads)].map(name=>[name,rows.map(r=>Math.abs(r.error[name][key]))]));
  function differences(a,b){
    const delta=values[b].map((v,i)=>v-values[a][i]);
    const outlier=delta.reduce((best,d,i)=>Math.abs(d)>Math.abs(delta[best])?i:best,0);
    return {maeChange:mean(delta),wins:delta.filter(d=>d< -1e-8).length,losses:delta.filter(d=>d>1e-8).length,
      ties:delta.filter(d=>Math.abs(d)<=1e-8).length,withoutLargestChange:delta.length>1?mean(delta.filter((_,i)=>i!==outlier)):null};
  }
  return {...Object.fromEntries(Object.entries(values).map(([name,v])=>[name,statistics(v)])),
    withinTenPercent:Object.fromEntries(Object.entries(values).map(([name,errors])=>[name,
      errors.filter((e,i)=>e<=Math.abs(rows[i].outcome[key])*.1).length/errors.length])),
    addingVision:differences("hidden","vision"),addingVisionToResidual:differences("hiddenResidual","visionResidual"),
    versusPlanner:differences("quote","visionResidual"),versusAdjustedPlanner:differences("adjustedPlanner","visionResidual"),
    versusFacts:differences("factsResidual","visionResidual")};
}

export function summarize(rows){
  assert.ok(rows.length,"No paired predictions");
  return {pairs:rows.length,seconds:compare(rows,"seconds"),energy:compare(rows,"energy")};
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const dir=process.argv[2];
  if(!dir)throw Error("Provide a directory of recorded panorama traces");
  const trials=readdirSync(dir).filter(name=>name.endsWith(".json.gz")).sort()
    .map(name=>replay(JSON.parse(gunzipSync(readFileSync(join(dir,name)),{maxOutputLength:64*1024*1024}))));
  assert.equal(new Set(trials.map(t=>JSON.stringify([t.city,t.seed]))).size,trials.length,"Duplicate trial");
  assert.equal(new Set(trials.map(t=>t.digest)).size,1,"Use a separate directory per visual model");
  assert.equal(new Set(trials.map(t=>t.extrapolation)).size,1,"Use a separate directory per extrapolation rule");
  assert.equal(new Set(trials.map(t=>t.calibration)).size,1,"Use a separate directory per calibration rule");
  const totals=Object.fromEntries(["offers","delivered","featured","frames","skipped","failed"].map(key=>[key,trials.reduce((n,t)=>n+t[key],0)]));
  const report={format:1,model:modelName,digest:trials[0].digest,totals:{...totals,...summarize(trials.flatMap(t=>t.rows))},
    trials:trials.map(({rows,...run})=>({...run,...summarize(rows)}))};
  console.log(JSON.stringify(report,null,2));
}
