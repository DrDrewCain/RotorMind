import test from "node:test";
import assert from "node:assert/strict";
import {cityArea} from "../../scripts/city_layer.js";
import {streetShapes,crossingStreets,laneRuns,rowsBetween,lengthsOf,drawnWidth,TAPER_M} from "../../scripts/city_ribbons.js";
import {readCity} from "./city_file.mjs";

const S=.25;
const road=(id,w,line,tags={})=>({id,c:"secondary",n:"Main",w:w*S,line,...tags});
const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const endRow=(shape,line,at)=>gap(line[0],at)<1e-9?shape.rows[0]:shape.rows.at(-1);
const sameEdges=(a,b)=>Math.min(Math.max(gap(a.left,b.left),gap(a.right,b.right)),Math.max(gap(a.left,b.right),gap(a.right,b.left)));

test("pieces of one street meet edge to edge whichever way each is mapped, even at a bend",()=>{
  const node=[40,0],a=road("a",9.9,[[0,0],node]),b=road("b",13.2,[[70,18],node]);
  const shapes=streetShapes([a,b],S),[p,q]=[a,b].map(r=>endRow(shapes.get(r),r.line,node));
  assert.ok(sameEdges(p,q)<1e-9);
  assert.ok(Math.abs(gap(p.left,p.right)*Math.cos(Math.atan2(18,30)/2)-11.55*S)<1e-9);
  for(const r of [a,b])assert.ok(Math.abs(gap(shapes.get(r).rows[0].left,shapes.get(r).rows[0].right)-r.w)<1e-9);
});

test("a short piece between two widths does not hold a step of its own",()=>{
  const line=[road("a",6.6,[[0,0],[20,0]]),road("b",16.5,[[20,0],[20.5,0]]),road("c",9.9,[[20.5,0],[60,0]])],shapes=streetShapes(line,S);
  const rows=line.flatMap(r=>shapes.get(r).rows.map(row=>({x:row.left[0],half:Math.abs(row.left[1])})));
  rows.slice(1).forEach((row,i)=>assert.ok(Math.abs(row.half-rows[i].half)<=Math.abs(row.x-rows[i].x)*.5+1e-9,JSON.stringify([rows[i],row])));
  assert.ok(Math.max(...rows.map(r=>r.half*2))<13.2*S);
});

test("only a straight continuation is joined: side streets, sharp turns, tunnels and driveways keep their own width",()=>{
  const main=road("a",9.9,[[0,0],[40,0]]),even=r=>shapes.get(r).rows.every(row=>Math.abs(gap(row.left,row.right)-r.w)<1e-9);
  const side=road("b",6.6,[[40,0],[40,30]]),drive=road("c",4,[[40,0],[80,0]],{c:"service",n:undefined}),tunnel=road("d",13.2,[[40,0],[90,0]],{t:1});
  const shapes=streetShapes([main,side,drive,tunnel],S);
  assert.ok(!shapes.has(tunnel));
  for(const r of [main,side,drive])assert.ok(even(r),r.id);
  const lane=road("e",2.5,[[40,0],[80,0]],{c:"cycleway"}),beside=streetShapes([main,lane],S);
  assert.deepEqual([main,lane].map(r=>beside.get(r).joins.length),[0,0]);
});

test("where a street splits in two, the straightest branch carries it on",()=>{
  const trunk=road("a",13.2,[[0,0],[40,0]]),straight=road("b",6.6,[[40,0],[80,1]]),bent=road("c",6.6,[[40,0],[70,12]]);
  const shapes=streetShapes([trunk,bent,straight],S);
  assert.deepEqual(shapes.get(trunk).joins,[straight]);
  assert.deepEqual(shapes.get(bent).joins,[]);
});

for(const slug of ["chicago-downtown","amsterdam","tokyo"])test(slug+": no street steps in width where it continues, and the map data stays as it was",()=>{
  const area=cityArea(readCity(slug)),scale=area.scale,before=JSON.stringify(area.roads),shapes=streetShapes(area.roads,scale);
  let joints=0,uneven=0;
  for(const [r,shape] of shapes){
    const length=lengthsOf(r.line).at(-1);
    assert.deepEqual([shape.rows[0].along,shape.rows.at(-1).along],[0,length]);
    for(const row of shape.rows){
      const middle=[(row.left[0]+row.right[0])/2,(row.left[1]+row.right[1])/2];
      assert.ok(r.line.slice(1).some((q,i)=>Math.abs(gap(r.line[i],middle)+gap(middle,q)-gap(r.line[i],q))<1e-6),r.id+" keeps its centre line");
    }
    for(const other of shape.joins){
      const [node,...more]=[r.line[0],r.line.at(-1)].filter(p=>[other.line[0],other.line.at(-1)].some(q=>gap(p,q)<1e-9));
      if(more.length||[r,other].some(({line})=>gap(line[0],line.at(-1))<1e-9))continue;
      assert.ok(sameEdges(endRow(shape,r.line,node),endRow(shapes.get(other),other.line,node))<1e-6,r.id+" meets "+other.id);
      joints++;
      if(Math.abs(drawnWidth(r)-drawnWidth(other))>1e-9)uneven++;
    }
  }
  assert.ok(joints>500&&uneven>100,joints+" joints, "+uneven+" uneven");
  assert.equal(JSON.stringify(area.roads),before);
});

test("a taper reaches no further than its own length from the joint",()=>{
  const a=road("a",9.9,[[0,0],[40,0]]),b=road("b",13.2,[[40,0],[80,0]]),{rows}=streetShapes([a,b],S).get(a);
  const far=rows.filter(r=>r.along<=40-TAPER_M*S+1e-9);
  assert.ok(far.length>=2&&far.every(r=>Math.abs(gap(r.left,r.right)-9.9*S)<1e-9));
});

test("a bike lane breaks only across the streets it crosses, not beside the one it follows",()=>{
  const along=road("a",16,[[0,0],[100,0]]),across=road("b",8,[[50,-40],[50,40]],{n:"Cross"}),under=road("c",8,[[70,-40],[70,40]],{t:1});
  const line=[[0,1.5],[100,1.5]],runs=laneRuns(line,crossingStreets([along,across,under]),S);
  assert.deepEqual(runs,[{from:0,to:49,crossing:false},{from:49,to:51,crossing:true},{from:51,to:100,crossing:false}]);
});

test("a bike lane that ends inside a junction, or crosses a dual carriageway, breaks once",()=>{
  const cross=[road("a",7,[[50,-40],[50,40]]),road("b",7,[[52,40],[52,-40]])],streets=crossingStreets(cross);
  assert.deepEqual(laneRuns([[0,0],[100,0]],streets,S).map(r=>r.crossing),[false,true,false]);
  assert.deepEqual(laneRuns([[0,0],[51,0]],streets,S).map(r=>r.crossing),[false,true]);
  assert.deepEqual(laneRuns([[0,0],[20,0]],streets,S),[{from:0,to:20,crossing:false}]);
});

test("a bike lane breaks where another bike lane crosses it, but not at the bend where it goes on as the next piece",()=>{
  const lane=(id,line)=>road(id,2.5,line,{c:"cycleway",n:undefined}),a=lane("a",[[0,0],[50,0]]),b=lane("b",[[50,0],[80,30]]),c=lane("c",[[25,-20],[25,20]]);
  const shapes=streetShapes([a,b,c],S),streets=crossingStreets([a,b,c]);
  assert.deepEqual(shapes.get(a).joins,[b]);
  assert.deepEqual(laneRuns(a.line,streets,S,way=>way!==a&&!shapes.get(a).joins.includes(way)).map(r=>r.crossing),[false,true,false]);
  assert.ok(sameEdges(shapes.get(a).rows.at(-1),shapes.get(b).rows[0])<1e-9);
  assert.ok(Math.abs(gap(shapes.get(a).rows[0].left,shapes.get(a).rows[0].right)-2.5*S)<1e-9);
});

test("a bike lane that crosses a street at its bend is broken over the whole width of the street",()=>{
  const bent=[road("a",8,[[0,0],[50,0],[100,10]])],split=[road("a",8,[[0,0],[50,0]]),road("b",8,[[50,0],[100,10]])];
  for(const streets of [bent,split]){
    const [before,over,after,...rest]=laneRuns([[49,10],[51,-10]],crossingStreets(streets),S);
    assert.deepEqual([before.crossing,over.crossing,after.crossing,rest.length],[false,true,false,0]);
    assert.ok(over.to-over.from>1.95&&over.to-over.from<2.1,String(over.to-over.from));
  }
  const ending=crossingStreets([road("a",8,[[0,0],[50,0]])]);
  assert.equal(laneRuns([[50.2,10],[50.2,-10]],ending,S).length,1);
});

test("a stretch cut out of a street keeps its edges and its measure along the street",()=>{
  const a=road("a",9.9,[[0,0],[40,0]]),b=road("b",13.2,[[40,0],[80,0]]),{rows}=streetShapes([a,b],S).get(a);
  const part=rowsBetween(rows,10,39.5);
  assert.deepEqual([part[0].along,part.at(-1).along],[10,39.5]);
  assert.ok(Math.abs(part[0].left[1]-9.9*S/2)<1e-9&&part.at(-1).left[1]>9.9*S/2&&part.at(-1).left[1]<rows.at(-1).left[1]);
  assert.deepEqual(rowsBetween(part,0,20).map(r=>r.along),[10,20]);
  assert.equal(rowsBetween(rows,0,Infinity),rows);
});
