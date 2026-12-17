import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {expedition,airspace,packagesFor,formation,createFleet} from "../../scripts/flight.js";
import {placeChargers,createEnergy,policy} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds} from "../../scripts/delivery.js";
import {teaches} from "../../scripts/policy.js";
import * as LW from "../../scripts/living_world.js";

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const blank=new Uint8ClampedArray(160*96*4),frame=1/60;
const storm={temperature:5,windSpeed:16,windGust:25,windToward:[1,0]};
const calm={temperature:5,windSpeed:2,windGust:3,windToward:[1,0]};
const stormSeconds=40;

function stormAloft(){
  let weather=null;
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const poses=formation(space,space.home,6).map(p=>({...p,yaw:0}));
  const from=site.points.find(point=>point.role==="pickup"),to=site.points.find(point=>point.role==="drop"),parcel=parcelKinds[0];
  const energy=createEnergy(space,6,{}),rows=[],trips=[];
  const fleet=createFleet(space,poses,row=>rows.push(row),()=>{},{energy,air:()=>weather});
  fleet.onTrip(trip=>trips.push(trip));
  fleet.send("survey");
  fleet.deliver({id:"W1",kind:"deliver",from,to,parcel,payload:parcel.kg,due:3600,placed:"auto"});
  const run=(seconds,done=()=>false)=>{
    for(let n=0;n<seconds*60&&!done();n++){
      fleet.tick(frame);
      if(fleet.scanning)fleet.observe(blank,160,96);
    }
    return done();
  };
  const errand=()=>fleet.errands.find(e=>e.id==="W1");
  const flyingToDrop=()=>{const job=errand();return Boolean(job?.carrying&&!job.winch&&job.set.x===to.set.x&&job.set.z===to.set.z&&Math.hypot(...Object.values(fleet.velocities[job.index]))>1);};
  assert.ok(run(600,flyingToDrop),"the parcel never left the pickup");
  const i=errand().index;
  weather=storm;
  const stormAt=fleet.clock,last={...poses[i]};
  let stillInStorm=0;
  const words=[];
  run(stormSeconds,()=>{
    const p=poses[i];
    if(Math.hypot(p.x-last.x,p.y-last.y,p.z-last.z)===0)stillInStorm+=frame;
    Object.assign(last,p);
    if(fleet.clock-stormAt>=stormSeconds/2&&!words.length)words.push(fleet.send("D"+(i+1)+" home")??"");
    return !errand()?.carrying;
  });
  const setDownInStorm=!errand()?.carrying;
  weather=calm;
  run(900,()=>!errand());
  return {i,to,parcel,words,setDownInStorm,stillInStorm,trip:trips.find(report=>report.job?.id==="W1")};
}

test("a carrier in the air whose drop leg becomes too windy for the drone holds with the parcel aboard as one held after charging does, says the same words, and flies it there once the wind eases",()=>{
  const {i,to,parcel,words,setDownInStorm,trip}=stormAloft();
  assert.equal(setDownInStorm,false,"D"+(i+1)+" flew the parcel to "+to.name+" and set it down in wind above its rating");
  assert.match(words[0]??"",new RegExp("D"+(i+1)+" is carrying the "+parcel.label+" to "+to.name+", and waits for the wind with it aboard: it flies it there once the wind eases\\."),"D"+(i+1)+" said: "+words[0]);
  assert.equal(trip?.outcome,"delivered","the parcel was not delivered once the wind eased");
});

test("a carrier held in the air by wind records every second it stood still in that wind as a wait for the wind, and its trip does not teach",()=>{
  const {trip,stillInStorm}=stormAloft();
  assert.ok(trip,"the trip never finished");
  const wind=trip.legs.reduce((sum,leg)=>sum+leg.waits.wind,0);
  assert.equal(teaches(trip),false,"the trip teaches: it names "+wind.toFixed(3)+" s of wind, the carrier stood still "+stillInStorm.toFixed(3)+" s in it");
  assert.ok(stillInStorm>stormSeconds/2,"the carrier stood still only "+stillInStorm.toFixed(2)+" s of the "+stormSeconds+" s of wind");
  assert.ok(wind>=stillInStorm-3*frame&&wind<=stillInStorm+policy.every+3*frame,"the trip names "+wind.toFixed(3)+" s of wind, the carrier stood still "+stillInStorm.toFixed(3)+" s in it: "+JSON.stringify(trip.legs.map(leg=>leg.waits)));
});
