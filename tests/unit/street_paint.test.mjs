import test from "node:test";
import assert from "node:assert/strict";
import {MARKING,PAINT,ROAD_PAINT,CROSSING_PAINT,paintLines,streetNetwork,streetStrips} from "../../scripts/street_paint.js";
import {cityArea} from "../../scripts/city_layer.js";
import {readCity} from "./city_file.mjs";

const clamp=v=>Math.max(0,Math.min(1,v)),mixed=(a,b,t)=>Array.isArray(a)?a.map((v,i)=>v+(b[i]-v)*t):a+(b-a)*t;
const GLSL={abs:Math.abs,floor:Math.floor,max:Math.max,fract:v=>v-Math.floor(v),step:(edge,v)=>v<edge?0:1,mix:mixed,fwidth:()=>0,vec3:(...c)=>c,
  smoothstep:(a,b,v)=>{const t=clamp((v-a)/(b-a));return t*t*(3-2*t);}};
const evaluated=(source,result)=>new Function(...Object.keys(GLSL),"cityMarking","cityGroundUv",source.replace(/\b(float|vec3) (?=city)/g,"let ")+"return "+result+";").bind(null,...Object.values(GLSL));
const road=evaluated(ROAD_PAINT,"{paint:cityPaint,colour:cityPaintColour}"),crossing=evaluated(CROSSING_PAINT,"{paint:cityStripe,colour:cityStripeColour}");
const wrapped=(v,every)=>((v%every)+every)%every;
const near=(a,b)=>Math.abs(a-b)<2e-6;
const isOn=(on,along)=>!on||wrapped(along-on.from,on.every)<on.to-on.from;
const lineAt=(lines,across,along)=>lines.find(l=>Math.abs(across-l.at)<l.half&&isOn(l.on,along));
const nearEdge=(lines,across,along)=>lines.some(l=>Math.abs(Math.abs(across-l.at)-l.half)<.004||l.on&&[l.on.from,l.on.to].some(at=>{const d=wrapped(along-at,l.on.every);return Math.min(d,l.on.every-d)<.004;}));

for(const [name,kind] of Object.entries(MARKING))test("the "+name+" lines handed to other scenes lie where the page paints them",()=>{
  const shade=kind===MARKING.crossing?crossing:road;
  let painted=0;
  for(const width of [2,2.5,4,5.9,6,6.6,9.9,13.2,16.5,19.8]){
    const lines=paintLines([kind,width]);
    for(let across=-width/2+.013;across<width/2;across+=.031)for(let along=.01;along<PAINT.dash;along+=.37){
      if(nearEdge(lines,across,along))continue;
      const line=lineAt(lines,across,along),{paint,colour}=shade({x:kind,y:width},{x:along,y:.5+across/width});
      assert.equal(paint>.5,Boolean(line),[name,width,across.toFixed(3),along.toFixed(2),paint].join(" "));
      if(line){painted++;assert.ok(colour.every((v,i)=>Math.abs(v-line.colour[i])<1e-9),name);}
    }
  }
  assert.equal(painted>0,kind>MARKING.none);
});

test("the strips of a city are its drawn streets, driveways and bike lanes, cut end to end",()=>{
  const area=cityArea(readCity("chicago-downtown")),{shapes}=streetNetwork(area),strips=streetStrips(area);
  assert.equal(streetNetwork(area),streetNetwork(area));
  for(const [way,own] of Map.groupBy(strips,s=>s.way)){
    const {rows}=shapes.get(way);
    assert.ok(near(own[0].rows[0].along,rows[0].along)&&near(own.at(-1).rows.at(-1).along,rows.at(-1).along),way.id);
    own.slice(1).forEach((s,i)=>assert.ok(near(s.rows[0].along,own[i].rows.at(-1).along),way.id));
  }
  assert.deepEqual([...new Set(strips.map(s=>s.surface))].sort(),["drive","lane","road"]);
  assert.equal(new Set(strips.map(s=>s.way)).size,shapes.size);
});
