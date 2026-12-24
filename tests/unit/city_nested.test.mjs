import test from "node:test";
import assert from "node:assert/strict";
import {holdersOf} from "../../scripts/city_nested.js";
import {cityArea,cityLookup,cityWorld,denseCore,drawnSolids,gridAt,storefronts} from "../../scripts/city_layer.js";
import {readCity} from "./city_file.mjs";

const rect=(x0,z0,x1,z1)=>[[[x0,z0],[x1,z0],[x1,z1],[x0,z1]]];
const solid=(id,rings,h,tags={})=>({id,rings,h,mh:0,hs:"tag",...tags});
const kept=(solids,parts=[])=>{const holders=holdersOf(parts,solids);return [...parts,...solids].filter(f=>!holders.has(f)).map(f=>f.id);};
const pitched=(eave,top,known=true)=>({roof:{known,eave,top}});
const outlineOf=({id,g,h,hs})=>({id,h,mh:0,hs,rings:g.map(line=>line.reduce((out,v,i)=>{
  if(i%2)return out;
  const [x,z]=out.at(-1)??[0,0];
  return [...out,[x+v/10,z+line[i+1]/10]];
},[]))});

const museumPark=[
  {id:"w151479983",h:60,hs:"levels",g:[[-2287,17267,0,41,210,-5,-1,-39,17,0,-13,-580,-20,1,-1,-40,-203,4,2,37,-19,0,12,581]]},
  {id:"w151479985",h:85,hs:"tag",g:[[-2287,17308,210,-5,-1,-39,17,0,-13,-580,-20,1,-1,-40,-304,6,2,77,-52,1,11,502,11,0,1,48,36,-1,1,18,102,-2]]}
].map(outlineOf);

test("the 60 m copy of Museum Park Tower 1 is left out of the 85 m tower it stands in, whichever is listed first",()=>{
  assert.deepEqual(kept(museumPark),["w151479985"]);
  assert.deepEqual(kept([...museumPark].reverse()),["w151479985"]);
  assert.equal(holdersOf([],museumPark).get(museumPark[0]),museumPark[1]);
});

test("a solid is left out from nine tenths of its footprint inside another and stays below that",()=>{
  const tower=solid("tower",rect(0,0,40,40),50),reaching=out=>solid("low",rect(20+out,10,40+out,30),20);
  assert.deepEqual(kept([tower,reaching(0)]),["tower"]);
  assert.deepEqual(kept([tower,reaching(1.8)]),["tower"]);
  assert.deepEqual(kept([tower,reaching(2.2)]),["tower","low"]);
  assert.deepEqual(kept([tower,reaching(10)]),["tower","low"]);
});

test("a part mapped with its height is a setback and stays while more than a fiftieth of it shows beside a taller part",()=>{
  const tower=solid("tower",rect(0,0,40,40),128),base=(out,tags)=>solid("base",rect(0,0,40,40+out),15,tags);
  assert.deepEqual(kept([],[tower,base(3)]),["tower","base"]);
  assert.deepEqual(kept([],[tower,base(.6)]),["tower"]);
  assert.deepEqual(kept([],[tower,base(3,{hs:"estimate"})]),["tower"]);
  assert.deepEqual(kept([base(3)],[tower]),["tower"]);
  assert.deepEqual(kept([tower,base(3)]),["tower"]);
});

test("a part stays instead of an outline equal to it",()=>{
  assert.deepEqual(kept([solid("outline",rect(0,0,20,20),30)],[solid("part",rect(0,0,20,20),30)]),["part"]);
});

test("two solids that only together cover a third leave it drawn",()=>{
  assert.deepEqual(kept([solid("west",rect(0,0,20,20),30),solid("east",rect(20,0,40,20),30),solid("across",rect(10,5,30,15),10)]),["west","east","across"]);
});

test("a tower on a podium, a raised part above it, a raised roof over a hut and neighbours that touch all stay",()=>{
  const podium=solid("podium",rect(0,0,60,60),12);
  assert.deepEqual(kept([podium,solid("tower",rect(10,10,30,30),90)]),["podium","tower"]);
  assert.deepEqual(kept([podium,solid("upper",rect(10,10,30,30),40,{mh:12})]),["podium","upper"]);
  assert.deepEqual(kept([podium,solid("slab",rect(10,10,30,30),12.2)]),["podium","slab"]);
  assert.deepEqual(kept([solid("canopy",rect(0,0,60,60),9,{mh:6}),solid("hut",rect(10,10,20,20),4)]),["canopy","hut"]);
  assert.deepEqual(kept([solid("left",rect(0,0,20,20),30),solid("right",rect(20,0,40,20),20)]),["left","right"]);
});

test("a building in another's courtyard stays",()=>{
  const court=solid("court",[...rect(0,0,60,60),rect(20,20,40,40)[0].toReversed()],30);
  assert.deepEqual(kept([court,solid("chapel",rect(22,22,38,38),10)]),["court","chapel"]);
});

test("exactly one of equal copies stays, the one of known height first and else the first listed",()=>{
  const copy=(id,tags)=>solid(id,rect(0,0,20,20),30,tags);
  assert.deepEqual(kept([copy("a"),copy("b")]),["a"]);
  assert.deepEqual(kept([copy("a"),copy("b"),copy("c")]),["a"]);
  assert.deepEqual(kept([copy("guess",{hs:"estimate"}),copy("known")]),["known"]);
  assert.deepEqual(kept([copy("guess",{hs:"estimate",h:36}),copy("known")]),["known"]);
  assert.deepEqual(kept([copy("a",pitched(20,30)),copy("b",pitched(20,30))]),["a"]);
  const holders=holdersOf([],[copy("a"),copy("b"),copy("c")]);
  assert.deepEqual([...holders.values()].map(f=>f.id),["a","a"]);
});

test("a chain of nested solids hides each one inside a solid that is drawn",()=>{
  const chain=[solid("inner",rect(20,20,30,30),10),solid("middle",rect(10,10,40,40),20),solid("outer",rect(0,0,60,60),30)];
  const holders=holdersOf([],chain);
  assert.deepEqual([...holders].map(([f,holder])=>[f.id,holder.id]),[["inner","outer"],["middle","outer"]]);
});

test("a guessed height gives way to a known one it is close to: a garage guessed at 63.7 m inside 900 North Michigan at 60 m",()=>{
  const store=solid("store",rect(0,0,120,100),60,{hs:"levels"}),garage=tags=>solid("garage",rect(5,5,60,70),63.7,{hs:"estimate",...tags});
  assert.deepEqual(kept([store,garage()]),["store"]);
  assert.deepEqual(kept([store,garage({hs:"tag"})]),["store","garage"]);
  assert.deepEqual(kept([store,garage({hs:"outline"})]),["store","garage"]);
  assert.deepEqual(kept([{...store,hs:"estimate"},garage()]),["store","garage"]);
  assert.deepEqual(kept([store,garage({mh:60})]),["store","garage"]);
});

test("a guess far above the known height stays, like the planetarium's 40 m dome on its 3 m base",()=>{
  const base=solid("w24825591",rect(0,0,80,66),3,{hs:"levels"}),dome=h=>solid("w766703208",rect(10,10,51,51),h,{hs:"estimate"});
  assert.deepEqual(kept([base,dome(40)]),["w24825591","w766703208"]);
  assert.deepEqual(kept([base,dome(3.6)]),["w24825591"]);
  assert.deepEqual(kept([base,dome(3.75)]),["w24825591","w766703208"]);
});

test("a mapped pitched roof hides only what stays below its eaves, so dormers and turrets stay",()=>{
  const wing=tags=>solid("wing",rect(0,0,80,20),15,tags),dormer=solid("dormer",rect(10,0,14,4),12.5,{mh:11});
  assert.deepEqual(kept([wing(pitched(11,15)),dormer]),["wing","dormer"]);
  assert.deepEqual(kept([wing(pitched(13,15)),dormer]),["wing"]);
  assert.deepEqual(kept([wing(pitched(11,15,false)),dormer]),["wing"]);
});

const chicago=readCity("chicago-downtown"),loop=cityArea(chicago);
const every=[...loop.buildings,...loop.parts],find=id=>every.find(f=>f.id===id);

test("Chicago draws one Museum Park Tower 1 and 900 North Michigan without the garage, and keeps the planetarium and the podium towers",()=>{
  const {outlines,parts}=drawnSolids(loop),drawn=new Set([...outlines,...parts].map(f=>f.id));
  for(const id of ["w151479983","w1283045515"])assert.equal(drawn.has(id),false,id);
  for(const id of ["w151479985","w31064552","w24825591","w766703208","w151544480","w151544481","w150720471","w150720478"])assert.ok(drawn.has(id),id);
});

test("every solid Chicago leaves out stands in one that is drawn, and nothing leaves the map",()=>{
  const drawn=new Set(drawnSolids(loop).outlines.concat(drawnSolids(loop).parts).map(f=>f.id)),left=every.filter(f=>f.within!==undefined);
  assert.ok(left.length>100&&left.length<200,"left out "+left.length);
  assert.deepEqual(left.filter(f=>!drawn.has(f.within)).map(f=>f.id),[]);
  assert.equal(loop.buildings.length,chicago.areas[0].buildings.length);
  assert.equal(loop.parts.length,chicago.areas[0].parts.length);
});

test("a solid whose holder a landmark model replaces is drawn again",()=>{
  const hidden=new Set(["w151479985"]);
  assert.ok(drawnSolids(loop,hidden).outlines.some(f=>f.id==="w151479983"));
  assert.ok(!drawnSolids(loop,new Set(["w31064552"])).outlines.some(f=>f.id==="w151479983"));
});

test("the map answers with the building that is drawn, and names and stops of one left out are still found",()=>{
  const lookup=cityLookup(loop),[x,z]=[-640,-2145].map(v=>v*loop.scale),garage=find("w1283045515");
  assert.ok(garage.h>find("w31064552").h);
  assert.equal(lookup.at(x,z).name,"900 North Michigan");
  assert.equal(lookup.place("Museum Park Tower 1").name,"Museum Park Tower 1");
  for(const name of ["1251 South Michigan","West Terminal Building"]){
    assert.ok(loop.buildings.some(b=>b.n===name&&b.within!==undefined),name+" is left out");
    assert.equal(lookup.place(name)?.name,name);
  }
  assert.equal(loop.places.length,chicago.areas[0].places.length);
  assert.ok(storefronts(loop).size>50);
});

test("an unnamed solid takes the name of one left out that fills at least half of it",()=>{
  const at=(id,g,h,tags)=>({id,g:[g],h,hs:"levels",k:"yes",...tags}),square=(x,z,l)=>[x*10,z*10,l*10,0,0,l*10,-l*10,0];
  const area={...chicago.areas[0],buildings:[at("w1",square(0,0,40),50),at("w2",square(1,1,36),20,{n:"Harbour Hotel"}),
    at("w3",square(100,0,40),50),at("w4",square(101,1,10),20,{n:"Corner Shop"})],parts:[],roads:[],paths:[],green:[],water:[],surfaces:[],landmarks:[],places:[]};
  const lookup=cityLookup(cityArea({...chicago,areas:[area]},0,1));
  assert.equal(lookup.at(20,20).name,"Harbour Hotel");
  assert.equal(lookup.at(105,5).name,"building");
  assert.equal(lookup.place("Corner Shop").name,"Corner Shop");
});

test("the height grid drones land and steer by follows the drawn roof",()=>{
  const garage=find("w1283045515"),store=find("w31064552"),[x,z]=[-640,-2145].map(v=>v*loop.scale);
  assert.ok(garage.within===store.id);
  assert.equal(gridAt(cityWorld(loop,{furniture:false,trees:false}).heights,x,z),store.h);
});

test("New York's fleet still starts where the map counts the most building, left out or not",()=>{
  const area=cityArea(readCity("new-york")),whole=list=>list.map(f=>({...f,within:undefined}));
  assert.ok([...area.buildings,...area.parts].some(f=>f.within!==undefined));
  assert.deepEqual(denseCore(area),denseCore({...area,buildings:whole(area.buildings),parts:whole(area.parts)}));
});
