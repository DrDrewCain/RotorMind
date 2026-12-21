import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {cityArea,streetGraph,streetLevelOf} from "../../scripts/city_layer.js";
import {cityLife} from "../../scripts/city_life.js";

const area=cityArea(JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url)))),0);
const graph=streetLevelOf(streetGraph(area)),scale=area.scale,DT=1/30;
const corners=[[-184.5,-175.4],[-184.6,-179],[-188.4,-179],[-188.2,-175.5]];
const nodeNear=([x,z])=>graph.nodes.reduce((best,n,i)=>Math.hypot(n.x-x,n.z-z)<Math.hypot(graph.nodes[best].x-x,graph.nodes[best].z-z)?i:best,0);
const square=corners.map(nodeNear).map(i=>graph.nodes[i]);
const centre={x:square.reduce((t,n)=>t+n.x,0)/4,z:square.reduce((t,n)=>t+n.z,0)/4};

function inside(p,ring,margin){
  let hit=false;
  for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const a=ring[i],b=ring[j];
    if(a.z>p.z!==b.z>p.z&&p.x<(b.x-a.x)*(p.z-a.z)/(b.z-a.z)+a.x)hit=!hit;
  }
  if(hit)return true;
  for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const a=ring[i],b=ring[j],dx=b.x-a.x,dz=b.z-a.z,t=Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.z-a.z)*dz)/(dx*dx+dz*dz)));
    if(Math.hypot(a.x+dx*t-p.x,a.z+dz*t-p.z)<margin)return true;
  }
  return false;
}

test("where State Street crosses both carriageways of Upper Wacker Drive the four nodes are one junction: a car takes all of it or waits outside",()=>{
  assert.ok(Math.max(...square.map(n=>Math.hypot(n.x-centre.x,n.z-centre.z)))<4,"the four nodes of the junction are found");
  const life=cityLife(graph,{scale,seed:4,radius:64});
  life.focusOn([centre]);
  let most=0,crossed=0,when=null;
  const was=new Set();
  for(let t=0;t<300;t+=DT){
    life.step(DT);
    const now=new Set(life.cars.filter(c=>c.way&&inside(c.pose,square,.5)));
    for(const c of now)if(!was.has(c))crossed++;
    if(now.size>most){most=now.size;when=+t.toFixed(1);}
    was.clear();for(const c of now)was.add(c);
  }
  assert.ok(crossed>=20,"only "+crossed+" cars went through");
  assert.equal(most,1,"two cars were in the junction at once at "+when+" s");
});
