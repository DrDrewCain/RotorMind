import {DASH_M,crossingStreets,dashStretch,drawnWidth,isBikeLane,isDriveway,isPavedStreet,laneRuns,lengthsOf,rowsBetween,streetShapes} from "./city_ribbons.js";

export const MARKING=Object.freeze({loose:-1,none:0,oneWay:1,twoWay:2,crossing:3,lane:4,laneCrossing:5});
export const PAINT=Object.freeze({lane:3.3,half:.06,centre:.12,centreFrom:6,edge:.16,shoulder:.4,dash:DASH_M,share:.25,gap:1,stripe:1,
  white:[.9,.9,.86],yellow:[.86,.68,.18],stripeLight:[.9,.9,.87],stripeDark:[.3,.31,.33]});

const LINK=/_link$/,MARKED_ROADS=new Set(["motorway","trunk","primary","secondary","tertiary","motorway_link","trunk_link","primary_link","secondary_link","tertiary_link","unclassified"]);
const stopsLines=way=>MARKED_ROADS.has(way.c)&&!LINK.test(way.c)&&!way.s;

export const TONE=Object.freeze({road:0x4b5056,drive:0xa6a39b,paved:0xb9b4a8,lane:0x5f6265,kerb:0x9d9b95});
export const LOOSE=Object.freeze({gravel:0xc6b89c,dirt:0x9b8467,sand:0xd6c69e,grass:0x86a565});
export const isPaved=way=>isDriveway(way)||isPavedStreet(way);

export const streetTone=way=>LOOSE[way.s]??(isDriveway(way)?TONE.drive:isBikeLane(way)?TONE.lane:isPavedStreet(way)?TONE.paved:TONE.road);

export function roadMarking(r,scale){
  return [r.s?MARKING.loose:!MARKED_ROADS.has(r.c)?MARKING.none:r.o?MARKING.oneWay:MARKING.twoWay,drawnWidth(r)/scale];
}

export function pathMarking(p,width){
  return [p.c==="crossing"?MARKING.crossing:isBikeLane(p)?MARKING.lane:MARKING.none,width];
}

export const lanesAcross=width=>Math.max(1,Math.floor(width/PAINT.lane+.5));

function laneLines(width){
  const lanes=lanesAcross(width),lane=width/lanes;
  return Array.from({length:lanes-1},(_,k)=>lane*(k+1)-width/2);
}

function splitLines(width){
  const side=Math.max(1,Math.floor(lanesAcross(width)*.5)),lane=width*.5/side;
  return Array.from({length:side-1},(_,k)=>lane*(k+1)).flatMap(at=>[-at,at]);
}

export function paintLines([kind,width]){
  const {half,dash,share,centre,centreFrom,edge,gap,stripe,white,yellow,stripeLight}=PAINT;
  const broken={every:dash,from:dash*(1-share)/2,to:dash*(1+share)/2},line=(at,colour,on)=>({at,half,colour,on});
  if(kind===MARKING.oneWay)return laneLines(width).map(at=>line(at,white,broken));
  if(kind===MARKING.twoWay)return [...(width>=centreFrom?[-centre,centre].map(at=>line(at,yellow,null)):[]),...splitLines(width).map(at=>line(at,white,broken))];
  if(kind===MARKING.crossing)return [{at:0,half:width/2,colour:stripeLight,on:{every:stripe,from:-stripe/4,to:stripe/4}}];
  if(kind===MARKING.lane||kind===MARKING.laneCrossing)return [edge-width/2,width/2-edge].map(at=>line(at,white,kind===MARKING.lane?null:{every:gap,from:0,to:gap/2}));
  return [];
}

const glsl=v=>Number.isInteger(v)?v+".":String(v),vec3=c=>"vec3("+c.map(glsl).join(",")+")";
const P=Object.fromEntries(Object.entries(PAINT).map(([k,v])=>[k,Array.isArray(v)?vec3(v):glsl(v)]));

export const ROAD_PAINT=`
    float cityW=max(cityMarking.y,.1),cityAcross=(cityGroundUv.y-.5)*cityW,cityAw=fwidth(cityAcross)+.001;
    float cityLanes=max(1.,floor(cityW/${P.lane}+.5)),cityDash=step(abs(fract(cityGroundUv.x/${P.dash})-.5),${P.share}*.5);
    float cityPaint=0.;
    vec3 cityPaintColour=${P.white};
    if(cityMarking.x>.5&&cityMarking.x<1.5){
      float cityLane=cityW/cityLanes;
      float cityGap=abs(fract((cityAcross+cityW*.5)/cityLane+.5)-.5)*cityLane;
      cityPaint=(1.-smoothstep(${P.half},${P.half}+cityAw,cityGap))*cityDash*step(${P.shoulder},cityW*.5-abs(cityAcross))*step(1.5,cityLanes);
    }
    if(cityMarking.x>1.5&&cityMarking.x<2.5){
      float cityHalfW=cityW*.5,cityPerSide=max(1.,floor(cityLanes*.5)),cityLane=cityHalfW/cityPerSide;
      float cityCentre=(1.-smoothstep(${P.half},${P.half}+cityAw,abs(abs(cityAcross)-${P.centre})))*step(${P.centreFrom},cityW);
      float cityGap=abs(fract(abs(cityAcross)/cityLane+.5)-.5)*cityLane;
      float citySplit=(1.-smoothstep(${P.half},${P.half}+cityAw,cityGap))*cityDash*step(.5,abs(cityAcross))*step(${P.shoulder},cityHalfW-abs(cityAcross))*step(1.5,cityPerSide);
      cityPaintColour=mix(cityPaintColour,${P.yellow},step(.5,cityCentre));
      cityPaint=max(cityCentre,citySplit);
    }
    if(cityMarking.x>3.5){
      float cityEdge=1.-smoothstep(${P.half},${P.half}+cityAw,abs(cityW*.5-abs(cityAcross)-${P.edge}));
      cityPaint=cityEdge*max(1.-step(4.5,cityMarking.x),step(fract(cityGroundUv.x/${P.gap}),.5));
    }
`;

export const CROSSING_PAINT=`
    float cityStripeAa=fwidth(cityGroundUv.x)+.001;
    float cityStripe=smoothstep(.5-cityStripeAa,.5+cityStripeAa,abs(fract(cityGroundUv.x/${P.stripe})-.5)*2.);
    vec3 cityStripeColour=mix(${P.stripeDark},${P.stripeLight},cityStripe);
`;

const networks=new WeakMap();

export function streetNetwork(area){
  if(!networks.has(area)){
    const shapes=streetShapes([...area.roads,...area.paths.filter(isBikeLane)],area.scale),ways=[...shapes.keys()];
    networks.set(area,{shapes,streets:crossingStreets(ways),junctions:crossingStreets(ways.filter(stopsLines))});
  }
  return networks.get(area);
}

export function roadRuns(area,r){
  const {shapes,junctions}=streetNetwork(area),marking=roadMarking(r,area.scale),own=[r,...shapes.get(r).joins],level=r.l??0;
  const whole=[{from:0,to:lengthsOf(r.line).at(-1)}];
  const runs=marking[0]>MARKING.none?laneRuns(r.line,junctions,area.scale,way=>!own.includes(way)&&(way.l??0)===level):whole;
  return runs.map(({from,to,crossing})=>({from,to,marking:crossing?[MARKING.none,marking[1]]:marking,dash:{from,stretch:dashStretch((to-from)/area.scale)}}));
}

export function bikeLaneRuns(area,p,line){
  const {shapes,streets}=streetNetwork(area),own=[p,...shapes.get(p)?.joins??[]],[,width]=pathMarking(p,drawnWidth(p)/area.scale);
  return laneRuns(line,streets,area.scale,way=>!own.includes(way)).map(({from,to,crossing})=>({from,to,marking:[crossing?MARKING.laneCrossing:MARKING.lane,width]}));
}

export function streetStrips(area){
  return [...streetNetwork(area).shapes].flatMap(([way,{rows}])=>{
    if(isPaved(way))return [{way,surface:"drive",rows,marking:[MARKING.none,drawnWidth(way)/area.scale]}];
    const lane=isBikeLane(way),runs=lane?bikeLaneRuns(area,way,way.line):roadRuns(area,way);
    return runs.map(({from,to,marking,dash={from:0,stretch:1}})=>({way,surface:lane?"lane":"road",rows:rowsBetween(rows,from,to),marking,dash}));
  });
}
