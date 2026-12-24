import {edgeIndex} from "./city_water.js";

export const TAPER_M=6,DASH_M=12;
const LEAST_WIDTH=.6,LEAST_PATH=.35,THROUGH=-.5,CROSSES=.5,MERGE_M=3,END_REACH=.12;

export const isDriveway=way=>way.c==="service";
export const isPavedStreet=way=>way.c==="pedestrian"&&!way.s;
export const isBikeLane=way=>way.c==="cycleway"&&!way.s;
export const drawnWidth=way=>isBikeLane(way)?Math.max(way.w||.5,LEAST_PATH):Math.max(way.w,LEAST_WIDTH);

export function segmentNormal(a,b){
  const dx=b[0]-a[0],dz=b[1]-a[1],l=Math.hypot(dx,dz)||1;
  return [-dz/l,dx/l];
}

function mitreAt(before,at,after){
  const [ax,az]=segmentNormal(before,at),[bx,bz]=segmentNormal(at,after);
  const mx=ax+bx,mz=az+bz,l=Math.hypot(mx,mz);
  if(l<1e-6)return [ax,az];
  const cos=Math.max(.5,(mx*ax+mz*az)/l);
  return [mx/l/cos,mz/l/cos];
}

export function mitre(line,i){
  if(i===0)return segmentNormal(line[0],line[1]);
  if(i===line.length-1)return segmentNormal(line[i-1],line[i]);
  return mitreAt(line[i-1],line[i],line[i+1]);
}

export function lengthsOf(line){
  const out=[0];
  for(let i=1;i<line.length;i++)out.push(out[i-1]+Math.hypot(line[i][0]-line[i-1][0],line[i][1]-line[i-1][1]));
  return out;
}

export function pointAt(line,lengths,at){
  const i=Math.max(1,Math.min(line.length-1,lengths.findIndex(v=>v>=at))),[p,q]=[line[i-1],line[i]],span=lengths[i]-lengths[i-1];
  const t=span?Math.max(0,Math.min(1,(at-lengths[i-1])/span)):0;
  return {x:p[0]+(q[0]-p[0])*t,z:p[1]+(q[1]-p[1])*t,dx:(q[0]-p[0])/(span||1),dz:(q[1]-p[1])/(span||1)};
}

export function sliceOf(line,lengths,a,b){
  const start=pointAt(line,lengths,a),end=pointAt(line,lengths,b);
  return [[start.x,start.z],...line.filter((_,i)=>lengths[i]>a&&lengths[i]<b),[end.x,end.z]];
}

function rowOf([x,z],[nx,nz],along,half,width){
  return {along,left:[x+nx*half,z+nz*half],right:[x-nx*half,z-nz*half],reach:half/width};
}

export function evenRows(line,half){
  const lengths=lengthsOf(line);
  return line.map((p,i)=>rowOf(p,mitre(line,i),lengths[i],half,half*2));
}

const nodeKey=([x,z])=>x+":"+z,streetKey=way=>way.c+"|"+(way.n??"");

function endsOf(road){
  const {line}=road,length=lengthsOf(line).at(-1);
  const start={road,length,at:line[0],next:line[1]},finish={road,length,at:line.at(-1),next:line.at(-2)};
  start.far=finish;
  finish.far=start;
  return [start,finish];
}

function turnBetween(a,b){
  const [ax,az]=segmentNormal(a.at,a.next),[bx,bz]=segmentNormal(b.at,b.next);
  return ax*bx+az*bz;
}

function straightest(ends){
  const taken=new Set();
  return ends.flatMap((a,i)=>ends.slice(i+1).map(b=>({a,b,turn:turnBetween(a,b)}))).filter(p=>p.turn<THROUGH).sort((p,q)=>p.turn-q.turn)
    .filter(({a,b})=>!taken.has(a)&&!taken.has(b)&&taken.add(a).add(b));
}

const kindOf=way=>isDriveway(way)?"drive":isBikeLane(way)?"lane":isPavedStreet(way)?"walk":"street";
const groupsOf=(ends,key)=>[...Map.groupBy(ends,e=>key(e.road)).values()];

function pairsAt(ends){
  return groupsOf(ends,kindOf).flatMap(met=>met.length===2?straightest(met):groupsOf(met,streetKey).flatMap(straightest));
}

function joinEnds(ends){
  const joined=new Map();
  for(const met of Map.groupBy(ends,e=>nodeKey(e.at)).values())for(const {a,b} of pairsAt(met))joined.set(a,b).set(b,a);
  return joined;
}

function areaBeyond(end,reach,joined){
  if(reach<=0)return 0;
  const next=joined.get(end);
  if(!next)return drawnWidth(end.road)*reach;
  const here=Math.min(next.length,reach);
  return drawnWidth(next.road)*here+areaBeyond(next.far,reach-here,joined);
}

function widthAt(start,at,taper,joined){
  const {road,length,far}=start,own=Math.min(length,at+taper)-Math.max(0,at-taper);
  return (areaBeyond(start,taper-at,joined)+drawnWidth(road)*own+areaBeyond(far,at+taper-length,joined))/(2*taper);
}

function shapeOf(start,taper,joined){
  const {road,length,far}=start,{line}=road,width=drawnWidth(road),lengths=lengthsOf(line);
  const before=joined.get(start),after=joined.get(far);
  const steps=at=>Math.abs(widthAt(start,at,taper,joined)-width)>1e-9;
  const cuts=[...(steps(0)?[taper]:[]),...(steps(length)?[length-taper]:[])].filter(at=>at>0&&at<length&&!lengths.some(l=>Math.abs(l-at)<1e-6));
  const normals=line.map((p,i)=>i===0&&before?mitreAt(before.next,p,line[1]):i===line.length-1&&after?mitreAt(line[i-1],p,after.next):mitre(line,i));
  const vertices=line.map((point,i)=>({point,normal:normals[i],along:lengths[i]}));
  const inserted=cuts.map(along=>{const p=pointAt(line,lengths,along);return {point:[p.x,p.z],normal:[-p.dz,p.dx],along};});
  const rows=[...vertices,...inserted].sort((a,b)=>a.along-b.along).map(v=>rowOf(v.point,v.normal,v.along,widthAt(start,v.along,taper,joined)/2,width));
  return {rows,width,joins:[before,after].filter(Boolean).map(e=>e.road)};
}

const between=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);

function rowAt(rows,along){
  const i=Math.max(1,rows.findIndex(r=>r.along>=along)),a=rows[i-1],b=rows[i],t=(along-a.along)/((b.along-a.along)||1);
  return {along,left:between(a.left,b.left,t),right:between(a.right,b.right,t),reach:a.reach+(b.reach-a.reach)*t};
}

export function rowsBetween(rows,from,to){
  const start=Math.max(rows[0].along,from),end=Math.min(rows.at(-1).along,to);
  if(start===rows[0].along&&end===rows.at(-1).along)return rows;
  return [rowAt(rows,start),...rows.filter(r=>r.along>start&&r.along<end),rowAt(rows,end)];
}

export function dashStretch(metres){
  return Math.round(metres/DASH_M)*DASH_M/metres;
}

export function streetShapes(roads,scale){
  const drawn=roads.filter(r=>!r.t&&r.line.length>1).map(endsOf).filter(([start])=>start.length>0),joined=joinEnds(drawn.flat());
  return new Map(drawn.map(([start])=>[start.road,shapeOf(start,TAPER_M*scale,joined)]));
}

function bendReach(line,i){
  if(i===0||i===line.length-1)return END_REACH;
  const [ax,az]=segmentNormal(line[i-1],line[i]),[bx,bz]=segmentNormal(line[i],line[i+1]);
  return Math.min(1,Math.tan(Math.acos(Math.max(-1,Math.min(1,ax*bx+az*bz)))/2));
}

export function crossingStreets(roads){
  const segments=roads.filter(r=>!r.t).flatMap(r=>{
    const half=drawnWidth(r)/2,past=r.line.map((_,i)=>half*bendReach(r.line,i));
    return r.line.slice(1).map((to,i)=>({way:r,from:r.line[i],to,half,past:[past[i],past[i+1]]}));
  });
  return {...edgeIndex(segments),widest:segments.reduce((most,s)=>Math.max(most,s.half),0)};
}

export function streetsNear({segments,cells,cell,widest},p,q){
  const found=new Set(),low=v=>Math.floor((v-widest)/cell),high=v=>Math.floor((v+widest)/cell);
  for(let i=low(Math.min(p[0],q[0]));i<=high(Math.max(p[0],q[0]));i++)
    for(let j=low(Math.min(p[1],q[1]));j<=high(Math.max(p[1],q[1]));j++)
      for(const k of cells.get(i+":"+j)??[])found.add(segments[k]);
  return found;
}

function crossingSpan([px,pz],[qx,qz],{from:[ax,az],to:[bx,bz],half,past:[early,late]}){
  const length=Math.hypot(qx-px,qz-pz),block=Math.hypot(bx-ax,bz-az);
  if(length<1e-9||block<1e-9)return null;
  const dx=(qx-px)/length,dz=(qz-pz)/length,ux=(bx-ax)/block,uz=(bz-az)/block,across=dz*ux-dx*uz,along=dx*ux+dz*uz;
  if(Math.abs(across)<CROSSES)return null;
  const [ox,oz]=[px-ax,pz-az],side=oz*ux-ox*uz,ahead=ox*ux+oz*uz;
  const sides=[(-half-side)/across,(half-side)/across].sort((a,b)=>a-b);
  const ends=Math.abs(along)<1e-9?(ahead<-early||ahead>block+late?[1,0]:[0,length]):[(-early-ahead)/along,(block+late-ahead)/along].sort((a,b)=>a-b);
  const from=Math.max(0,sides[0],ends[0]),to=Math.min(length,sides[1],ends[1]);
  return to>from?[from,to]:null;
}

function mergeSpans(spans,total,gap){
  const out=[];
  for(const [from,to] of spans.sort((a,b)=>a[0]-b[0])){
    const last=out.at(-1);
    if(last&&from-last[1]<gap)last[1]=Math.max(last[1],to);
    else out.push([from<gap?0:from,to]);
  }
  if(out.length&&total-out.at(-1)[1]<gap)out.at(-1)[1]=total;
  return out;
}

export function laneRuns(line,streets,scale,counts=()=>true){
  const lengths=lengthsOf(line),total=lengths.at(-1),spans=[];
  for(let i=1;i<line.length;i++)for(const street of streetsNear(streets,line[i-1],line[i])){
    const span=counts(street.way)?crossingSpan(line[i-1],line[i],street):null;
    if(span)spans.push(span.map(at=>lengths[i-1]+at));
  }
  const marks=[0,...mergeSpans(spans,total,MERGE_M*scale).flat(),total];
  return marks.slice(1).map((to,k)=>({from:marks[k],to,crossing:k%2===1})).filter(run=>run.to-run.from>1e-6);
}
