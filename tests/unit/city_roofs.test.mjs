import test from "node:test";
import assert from "node:assert/strict";
import {roofOf,roofHeight,ROOF_COVERS} from "../../scripts/city_roofs.js";
import {raiseRoof,cityArea,cityWorld,drawnSolids,gridAt,insideRings,seeded,signedArea,GRID_CELL,WORLD_SCALE} from "../../scripts/city_layer.js";
import {parapetFor} from "../../scripts/city_near.js";
import {readCity} from "./city_file.mjs";

const S=WORLD_SCALE;
const box=(l,w)=>[[[0,0],[l,0],[l,w],[0,w]]];
const ell=[[[0,0],[20,0],[20,8],[8,8],[8,20],[0,20]]];
const solid=(rings,h,tags={})=>({id:"w1001",mh:0,...tags,h:h*S,rings:rings.map(r=>r.map(([x,z])=>[x*S,z*S]))});
const polygonArea=ring=>Math.abs(signedArea(ring));
const footprint=rings=>rings.reduce((sum,r,i)=>sum+(i?-1:1)*polygonArea(r),0);
const covered=roof=>roof.faces.reduce((sum,f)=>sum+polygonArea(f.ring),0)+(roof.deck?footprint(roof.deck):0);

test("a building gets the same roof as in the Blender city builder",()=>{
  const cases=[["w1001",box(14,9),9,{}],["w1002",box(12,8),7,{}],["w1003",ell,12,{}],["w1004",box(14,9),9,{rs:"gambrel"}],
    ["w1005",box(14,9),14,{rs:"skillion",rh:2.5}],["w1006",box(30,9),9,{k:"office"}]];
  const built={
    Paris:[["ring",2.7,0x8a939a],["ring",2.1,0x8a939a],["ring",3,0x7b858d],["gambrel",4.05,0x7b858d],["skillion",2.5,0x8a939a],null],
    Amsterdam:[["hipped",3.2057,6448747],["hipped",3.15,6448747],null,["gambrel",4.05,12415824],["skillion",2.5,6448747],null],
    Munich:[["hipped",3.2057,11887946],["hipped",3.15,12415824],null,["gambrel",4.05,11887946],["skillion",2.5,12415824],null],
    Chicago:[["hipped",1.9475,7168600],["hipped",2.2559,8023133],null,["gambrel",4.05,7168600],["skillion",2.5,8023133],null],
    Tokyo:[["hipped",1.9475,5988195],null,null,["gambrel",4.05,5988195],["skillion",2.5,7031358],null],
    Rome:[["gabled",1.9475,11887946],["gabled",2.2559,12415824],null,["gambrel",4.05,11887946],["skillion",2.5,12415824],null]
  };
  for(const [city,wanted] of Object.entries(built))wanted.forEach((want,i)=>{
    const [id,rings,h,tags]=cases[i],roof=roofOf({...solid(rings,h,tags),id},S,city);
    const got=roof&&[roof.kind,+((roof.top-roof.eave)/S).toFixed(4),roof.colour];
    assert.deepEqual(got,want,city+" "+id);
  });
});

test("large, tall, elevated, flat-tagged and level-topped buildings stay flat",()=>{
  const flat=[solid(box(60,40),9),solid(box(14,9),60),solid(box(14,9),9,{rs:"flat"}),solid(box(14,9),9,{k:"parking"}),solid(box(14,9),9,{mh:4*S}),
    solid(box(14,9),9,{parts:1}),solid(box(14,9),9,{of:"w5"}),solid(box(1.5,9),9)];
  flat.forEach((f,i)=>assert.equal(roofOf(f,S,"Munich"),null,"case "+i));
  assert.equal(roofOf(solid(box(120,60),15),S,"Paris"),null);
  assert.ok(roofOf(solid(box(14,9),9),S,"Munich"));
});

test("every shape covers its outline once, faces up and keeps between the eaves and the mapped height",()=>{
  const random=seeded(5),turned=(ring,a,x,z)=>ring.map(([u,v])=>[x+u*Math.cos(a)-v*Math.sin(a),z+u*Math.sin(a)+v*Math.cos(a)]);
  const round=(r,n)=>[Array.from({length:n},(_,i)=>[r*Math.cos(2*Math.PI*i/n),r*Math.sin(2*Math.PI*i/n)])];
  const notched=(l,w)=>[[[0,0],[l,0],[l,w],[l*.6,w],[l*.6,w*.8],[0,w*.8]]];
  const tags=["gabled","hipped","half-hipped","pyramidal","skillion","saltbox","gambrel","mansard","round","dome","cone","onion"];
  let made=0;
  for(const rs of tags)for(let k=0;k<30;k++){
    const l=6+random()*24,w=5+random()*10,shape=k%3===0?notched(l,w):k%3===1&&["dome","cone","onion","pyramidal"].includes(rs)?round(w/2,16):box(l,w);
    const rings=shape.map(r=>turned(r,random()*6,random()*800-400,random()*800-400));
    const f=solid(k%2?rings:rings.map(r=>[...r].reverse()),12+random()*10,{rs}),roof=roofOf(f,S,"Berlin");
    assert.ok(roof,rs+" "+k);
    made++;
    assert.ok(Math.abs(covered(roof)-footprint(f.rings))<.01*footprint(f.rings),rs+" covers "+covered(roof)/footprint(f.rings));
    assert.equal(roof.top,f.h);
    let high=-Infinity;
    for(const {ring,plane:[a,b,c]} of roof.faces){
      assert.ok(signedArea(ring)<0,rs+" face turned over");
      for(const [x,z] of ring){const y=a*x+b*z+c;high=Math.max(high,y);assert.ok(y>roof.eave-1e-6&&y<roof.top+1e-6,rs+" leaves its height");}
    }
    assert.ok((roof.deck?roof.top:high)>roof.top-.13*(roof.top-roof.eave),rs+" never reaches its ridge");
  }
  assert.equal(made,tags.length*30);
});

test("walls meet the roof along every outline edge",()=>{
  for(const rs of ["gabled","hipped","skillion","gambrel","round","dome","saltbox","pyramidal"]){
    const roof=roofOf(solid(box(17,9),14,{rs}),S,"Berlin");
    for(const {from,to,tops} of roof.walls){
      const length=Math.hypot(to[0]-from[0],to[1]-from[1]);
      assert.deepEqual([tops[0][0],tops.at(-1)[0]],[0,1]);
      for(let i=1;i<tops.length;i++)for(const t of [0,.3,.7,1]){
        const at=tops[i-1][0]+(tops[i][0]-tops[i-1][0])*t,y=tops[i-1][1]+(tops[i][1]-tops[i-1][1])*t;
        const x=from[0]+(to[0]-from[0])*at,z=from[1]+(to[1]-from[1])*at,least=Math.min(...roof.faces.filter(f=>onFace(f.ring,x,z)).map(({plane:[a,b,c]})=>Math.abs(a*x+b*z+c-y)));
        assert.ok(least<1e-6,rs+" gap of "+least+" on a wall "+length);
      }
    }
  }
});

function onFace(ring,x,z){
  return ring.every(([ax,az],i)=>{const [bx,bz]=ring[(i+1)%ring.length];return (bx-ax)*(z-az)-(bz-az)*(x-ax)<=1e-7*Math.hypot(bx-ax,bz-az)+1e-9;});
}

test("courtyards get a sloped rim, and outlines too thin for one stay flat",()=>{
  const yard=[[[0,0],[40,0],[40,40],[0,40]],[[12,12],[28,12],[28,28],[12,28]]],roof=roofOf(solid(yard,15),S,"Paris");
  assert.equal(roof.kind,"ring");
  assert.equal(roof.deck.length,2);
  assert.ok(Math.abs(covered(roof)-footprint(roof.rings))<1e-6);
  assert.equal(roofHeight(roof,20*S,20*S),null);
  assert.equal(roofHeight(roof,6*S,20*S),15*S);
  assert.ok(roofHeight(roof,.5*S,20*S)<14*S);
  const thin=[[[0,0],[40,0],[40,40],[0,40]],[[.8,.8],[39.2,.8],[39.2,39.2],[.8,39.2]]],neck=[[[0,0],[12,0],[12,5],[30,5],[30,0],[42,0],[42,12],[30,12],[30,5.8],[12,5.8],[12,12],[0,12]]];
  assert.equal(roofOf(solid(thin,15),S,"Paris"),null);
  assert.equal(roofOf(solid(neck,15),S,"Paris"),null);
  assert.equal(roofOf(solid(yard,15,{rs:"gabled"}),S,"Berlin").kind,"ring");
  assert.equal(roofOf(solid(yard,15,{rs:"dome"}),S,"Berlin"),null);
});

test("a mapped roof colour and material win over the regional ones",()=>{
  const cover=tags=>ROOF_COVERS[roofOf(solid(box(14,9),9,{rs:"gabled",...tags}),S,"Munich").cover];
  assert.deepEqual([cover({}),cover({rm:"slate"}),cover({rm:"copper"}),cover({rm:"roof_tiles"})],["tile","slate","metal","tile"]);
  assert.equal(ROOF_COVERS[roofOf(solid(box(14,9),9),S,"Paris").cover],"metal");
  assert.equal(parapetFor({...solid(box(14,9),9),roof:roofOf(solid(box(14,9),9),S,"Munich")},S),null);
});

for(const slug of ["paris","munich","amsterdam"])test("in "+slug+" the height map follows the drawn roofs and never rises above the flat city",()=>{
  const area=cityArea(readCity(slug)),bare={...area,buildings:area.buildings.map(f=>({...f,roof:null})),parts:area.parts.map(f=>({...f,roof:null}))};
  const options={trees:false,rail:false,furniture:false},world=cityWorld(area,options),before=cityWorld(bare,options);
  let raised=0,lowered=0;
  world.heights.data.forEach((h,i)=>{if(h>before.heights.data[i])raised++;else if(h<before.heights.data[i])lowered++;});
  assert.ok(raised<=2,raised+" cells rose; only one an outline touches at a bare corner may");
  assert.ok(lowered>5000,"lowered "+lowered);
  assert.equal(world.tallest,before.tallest);
  assert.ok(world.solids.length<before.solids.length*3,"boxes "+before.solids.length+" to "+world.solids.length);
  const {outlines,parts}=drawnSolids(area),pitched=[...outlines,...parts].filter(f=>f.roof),random=seeded(3);
  assert.ok(pitched.length>.1*(outlines.length+parts.length));
  let seen=0,over=0;
  for(const {roof,rings} of pitched)for(let k=0;k<3;k++){
    const xs=rings[0].map(p=>p[0]),zs=rings[0].map(p=>p[1]),x=Math.min(...xs)+random()*(Math.max(...xs)-Math.min(...xs)),z=Math.min(...zs)+random()*(Math.max(...zs)-Math.min(...zs));
    const y=roofHeight(roof,x,z);
    if(y===null||x<area.extent[0]||x>=area.extent[1]||z<area.extent[2]||z>=area.extent[3])continue;
    seen++;
    const grid=gridAt(world.heights,x,z);
    assert.ok(grid>=y-1e-4,"the roof at "+x+","+z+" rises out of the height map");
    if(grid>y+GRID_CELL*2.2)over++;
  }
  assert.ok(seen>pitched.length&&over/seen<.25,over+" of "+seen);
});

test("a pitched roof fills the grid no higher than the slope allows in each cell",()=>{
  const roof=roofOf(solid(box(24,12),12,{rs:"gabled"}),S,"Berlin"),grid={x0:0,z0:0,cell:GRID_CELL,cols:12,rows:6,data:new Float32Array(72)};
  raiseRoof(grid,roof);
  const at=(x,z)=>grid.data[Math.floor(z/GRID_CELL)*12+Math.floor(x/GRID_CELL)];
  assert.ok(insideRings(roof.rings,3,.25)&&at(3,.25)<roof.top-.2&&at(3,.25)>roof.eave);
  assert.ok(Math.abs(at(3,1.4)-roof.top)<1e-6&&Math.abs(at(3,1.6)-roof.top)<1e-6);
});
