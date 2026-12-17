import test from "node:test";
import assert from "node:assert/strict";
import {airspace,packagesFor,createFleet,flownPath} from "../../scripts/flight.js";
import {createEnergy,policy,ASSUMPTIONS} from "../../scripts/energy.js";
import {hoverOver,parcelKinds} from "../../scripts/delivery.js";
import * as LW from "../../scripts/living_world.js";
import {chicago} from "./rest_groups.mjs";

const blank=new Uint8ClampedArray(160*96*4),frame=1/60;

function chicagoThree(){
  const site=chicago(3),space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const from=site.points.find(point=>point.name==="Jimmy John's"&&point.role==="pickup"),to=site.points.find(point=>point.name==="Art Institute Dormitory"&&point.role==="drop");
  return {site,space,from,to,pizza:parcelKinds.find(kind=>kind.name==="delivery_pizza_stack")};
}

test("a drone over Steffens Cafe & Bakery that must charge, and whose parcel needs only one point more, goes to the nearer mains bay rather than a farther swap, and leaves it once it has what it needs, not at 90%",()=>{
  const {site,space}=chicagoThree(),over=hoverOver(space,site.points.find(point=>point.name==="Steffens Cafe & Bakery").set);
  const poses=[over,...[1,2,3,4,5].map(k=>({x:over.x+3*k,y:over.y,z:over.z}))];
  const level=createEnergy(space,6).returnCost(over,{payload:0})+policy.reserve,wanted=level+1;
  const energy=createEnergy(space,6,{levels:[level,90,90,90,90,90]}),need=i=>i===0?wanted:null;
  const supply=leave=>energy.chargers[Number(leave.charger.slice(1))-1].supply;
  const sent=wanted=>energy.due(poses,policy.every,()=>true,wanted).leave.find(row=>row.index===0);
  const full=sent();
  energy.release(0);
  const quick=sent(need);
  assert.equal(supply(full),"swap","with no need given the drone goes to "+full.charger);
  assert.notEqual(quick.charger,full.charger);
  assert.equal(supply(quick),"mains","needing "+wanted.toFixed(1)+"% it goes to "+quick.charger);
  poses[0]=quick.bay;
  energy.step(poses,frame);
  let seconds=0,back=[];
  while(!back.includes(0)&&seconds<600){
    energy.step(poses,.25);
    seconds+=.25;
    back=energy.due(poses,.25,()=>true,need).back;
  }
  assert.ok(back.includes(0),"the drone was still charging after 600 s at "+energy.charge(0).toFixed(2)+"%");
  assert.ok(energy.charge(0)>=wanted&&energy.charge(0)<wanted+.1,"it left its bay at "+energy.charge(0).toFixed(2)+"% needing "+wanted.toFixed(2)+"%");
  assert.match(ASSUMPTIONS.parcelMargin,/^ASSUMPTION/);
});

test("Chicago seed 3: a lone drone at Jimmy John's at 25%, held in the air with a pizza aboard for the Art Institute Dormitory until it must charge, charges only what its drop, the way back and the reserve need with the margin, says so on its card, is not called back, and delivers",()=>{
  const {space,from,to,pizza}=chicagoThree();
  const poses=[{...hoverOver(space,from.set),yaw:0}];
  const energy=createEnergy(space,1,{levels:[25]}),rows=[],books=[],line={activity:"",detail:""};
  const fleet=createFleet(space,poses,row=>rows.push({...row,at:fleet.clock,chargeNow:poses.map((_,i)=>energy.charge(i))}),(activity,detail="")=>{line.activity=activity;line.detail=detail;},
    {energy,ledger:{record:event=>{books.push(event);return {accepted:true};}}});
  fleet.send("survey");
  fleet.deliver({id:"S29",kind:"deliver",from,to,parcel:pizza,payload:pizza.kg,due:3600});
  const run=(seconds,done)=>{
    for(let n=0;n<seconds*60&&!done();n++){
      fleet.tick(frame);
      if(fleet.scanning)fleet.observe(blank,160,96);
    }
    return done();
  };
  const errand=()=>fleet.errands.find(e=>e.id==="S29"),carrier=()=>rows.find(row=>row.event==="dispatch"&&row.id==="S29")?.drone-1;
  const flyingToDrop=()=>{const job=errand();return Boolean(job?.carrying&&!job.winch&&Math.hypot(...Object.values(fleet.velocities[job.index]))>1);};
  assert.ok(run(600,flyingToDrop),"the pizza never left Jimmy John's");
  const i=carrier(),sent=()=>rows.find(row=>row.event==="charge"&&row.drone===i+1);
  fleet.stop();
  assert.ok(run(900,()=>Boolean(sent())),"D"+(i+1)+" held in the air with the pizza and was never sent to charge, at "+energy.charge(i).toFixed(1)+"%");
  assert.equal(fleet.send("resume"),null);
  const docked=()=>energy.snapshot(poses).drones[i]==="charging";
  assert.ok(run(300,docked),"D"+(i+1)+" never reached a charger");
  const bay={...poses[i]},path=flownPath(space,bay,errand().point),margin=5;
  const need=energy.pathCost(bay,path,{payload:pizza.kg})+energy.returnCost(errand().point,{payload:pizza.kg})+policy.reserve+margin;
  assert.ok(need<policy.fullAt,"the drop needs "+need.toFixed(1)+"%");
  fleet.status();
  const card=line.detail.split(" · ")[0],shown="D"+(i+1)+" charging with the parcel on board, "+Math.round(energy.charge(i))+"% of "+Math.round(need)+"% needed";
  const charged=()=>rows.find(row=>row.event==="charged"&&row.drone===i+1);
  assert.ok(run(900,()=>Boolean(charged())),"D"+(i+1)+" was still on its charger after 900 s at "+energy.charge(i).toFixed(1)+"%, needing "+need.toFixed(1)+"%");
  const left=charged().chargeNow[i];
  assert.ok(left>=need&&left<need+.5,"D"+(i+1)+" left at "+left.toFixed(2)+"% where its drop needs "+need.toFixed(2)+"%");
  assert.equal(card,shown);
  let lowest=Infinity;
  const delivered=()=>books.find(book=>book.type==="delivered"&&book.id==="S29");
  assert.ok(run(600,()=>{if(poses[i].y-space.height(poses[i].x,poses[i].z)>.05)lowest=Math.min(lowest,energy.charge(i));return Boolean(delivered());}),"S29 was not delivered within 600 s of the charge");
  assert.equal(delivered().vehicle,"D"+(i+1));
  const after=rows.slice(rows.indexOf(charged())+1);
  assert.deepEqual(after.filter(row=>row.event==="charge"&&row.drone===i+1),[],"D"+(i+1)+" was called back to charge before it delivered");
  assert.ok(lowest>policy.reserve,"D"+(i+1)+" fell to "+lowest.toFixed(1)+"% in the air before it delivered");
  assert.equal(policy.parcelMargin,margin);
});
