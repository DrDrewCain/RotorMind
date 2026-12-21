import test from "node:test";
import assert from "node:assert/strict";
import {groundObstacles,groundNetwork,createGroundFleet,GROUND_KINDS} from "../../scripts/ground.js";
import {smallStreets} from "./guest_contract.mjs";

const streets=smallStreets();
const quiet={arrived(){},pickup(){},delivered(){},failed(){},released(){}};

for(const kind of ["rover","walker"]){
  test(kind+": a machine steps onto a crossing only when the street says no committed car will sweep its lane, and gives way at the kerb until then",()=>{
    const net=groundNetwork(streets.graph,{obstacles:groundObstacles(),scale:streets.scale,kind});
    const asked=[];
    let open=false;
    const fleet=createGroundFleet(net,{home:streets.home,count:1,seed:1,charge:100,crossing:()=>true,stepOn:(...question)=>{asked.push(question);return open;}});
    const guest=fleet.vehicles[0],dt=.25;
    assert.equal(guest.assign(streets.jobs.two,quiet),true);
    for(let t=0;t<900&&!asked.length;t+=dt)fleet.step(dt);
    assert.ok(asked.length>0,"the machine never asked before its crossing");
    const [node,lane,beyond,r,seconds,self]=asked[0],hold=guest.route.holds.find(h=>h.node===node);
    assert.ok(hold,"asked about a node that is not one of its crossings");
    assert.equal(self,guest.live);
    assert.ok(Math.abs(r-GROUND_KINDS[kind].half*streets.scale)<1e-9);
    assert.ok(Math.abs(seconds-hold.span/(GROUND_KINDS[kind].speed*streets.scale))<1e-9);
    assert.ok(lane.length>=2&&Math.hypot(lane[0][0]-lane.at(-1)[0],lane[0][1]-lane.at(-1)[1])>=hold.span*.9,"the lane asked about does not span the crossing");
    assert.ok(beyond.length>=2,"no room on the far side was asked about");
    for(let t=0;t<30;t+=dt)fleet.step(dt);
    assert.ok(Math.abs(guest.along-hold.s)<1e-6,"stepped on while refused: "+guest.along+" vs kerb "+hold.s);
    assert.equal(guest.waiting,"giveWay");
    open=true;
    for(let t=0;t<120&&guest.along<=hold.s+hold.span;t+=dt)fleet.step(dt);
    assert.ok(guest.along>hold.s+hold.span,"never crossed once allowed");
  });
}
