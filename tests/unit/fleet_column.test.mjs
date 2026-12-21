import test from "node:test";
import assert from "node:assert/strict";
import {airspace,packagesFor,valley,oneAtATime,SETTLE_EFFORT} from "../../scripts/flight.js";
import {hash,rng} from "../../scripts/living_world.js";

const stride=7,second=60;

function scene(){
  const seed=11,site=valley(seed,"small",rng(seed)),space=airspace(site,packagesFor(site,rng(hash(seed,"parcels"))));
  const at=(x,z,y=3)=>({x:space.home.x+x,y:space.height(space.home.x+x,space.home.z+z)+y,z:space.home.z+z,yaw:0});
  const poses=[at(4,4),at(4,4,4.5),at(-14,-14),at(-14,-6)];
  const targets=[at(-6,4),at(4,-6),at(-10,-14),at(14,6)];
  assert.ok([...poses,...targets].every(p=>space.safe(p.x,p.y,p.z)),"the scene itself is not flyable");
  return {space,poses,targets};
}

function settled(space,poses,targets){
  const sent=[],prefix=poses.map(p=>Float64Array.of(p.x,p.y,p.z,0,0,0,0));
  const steps=oneAtATime(space,prefix,0,targets,[...poses.keys()],{elapsed:()=>0,going:(group,plan)=>sent.push({group,tracks:plan.tracks}),flyable:()=>()=>true,limit:SETTLE_EFFORT});
  let result=steps.next();
  while(!result.done)result=steps.next();
  return {sent,result:result.value};
}

const at=(track,n)=>{
  const k=Math.min(n,track.end)*stride;
  return {x:track.data[k],y:track.data[k+1],z:track.data[k+2]};
};
const tooNear=(a,b)=>Math.abs(a.y-b.y)<1&&Math.hypot(a.x-b.x,a.z-b.z)<1.2;
const reaches=(track,target)=>{
  const end=at(track,track.end);
  return Math.hypot(end.x-target.x,end.y-target.y,end.z-target.z)<1e-6;
};
const groupOf=(sent,i)=>sent.find(({group})=>group.includes(i));

test("of four drones at rest, two of them in one column, the drone with a short hop arrives in the time its own way takes, not when the longest way of the four ends",()=>{
  const {space,poses,targets}=scene();
  const alone=settled(space,[poses[2]],[targets[2]]).sent[0].tracks[0].end;
  const {sent,result}=settled(space,poses,targets);
  assert.deepEqual(result.waiting.map(i=>"D"+(i+1)),[],"these found no way");
  const hop=groupOf(sent,2),far=groupOf(sent,3);
  assert.ok(hop,"the short hop was never sent");
  const arrives=hop.tracks[2].end,longest=far.tracks[3].end;
  assert.ok(reaches(hop.tracks[2],targets[2]),"the short hop's way does not end at its goal");
  assert.ok(arrives<=alone+second,"the short hop arrives at frame "+arrives+", its own way alone takes "+alone+" frames and the longest way of the four ends at "+longest+"; it was sent with D"+hop.group.map(i=>i+1).join(", D"));
});

test("the two drones in one column are still planned together, and no two of the four ways ever come inside the separation",()=>{
  const {space,poses,targets}=scene();
  const {sent}=settled(space,poses,targets);
  const lower=groupOf(sent,0),upper=groupOf(sent,1);
  assert.ok(lower&&upper,"a drone of the column was never sent");
  assert.equal(lower,upper,"the column was split: D1 with D"+lower.group.map(i=>i+1).join(", D")+", D2 with D"+upper.group.map(i=>i+1).join(", D"));
  const tracks=sent.at(-1).tracks,length=Math.max(...tracks.map(track=>track.end));
  targets.forEach((target,i)=>assert.ok(reaches(tracks[i],target),"D"+(i+1)+" does not end at its goal"));
  const near=[];
  for(let n=0;n<=length;n++)tracks.forEach((mine,i)=>tracks.slice(i+1).forEach((theirs,k)=>{if(tooNear(at(mine,n),at(theirs,n)))near.push("D"+(i+1)+" and D"+(i+2+k)+" at frame "+n);}));
  assert.deepEqual(near.slice(0,5),[]);
});
