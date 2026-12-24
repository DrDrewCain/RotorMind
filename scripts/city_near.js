import {streetShapes,isDriveway,isBikeLane} from "./city_ribbons.js";

const MITRE_LIMIT=2.5,KERB_STEP=2,KERB_DEPTH=.3;
export const KERB=Object.freeze({half:.08,height:.14});
export const KERB_CLASSES=new Set(["primary","secondary","tertiary","residential","unclassified","living_street","trunk","primary_link","secondary_link","tertiary_link"]);
const PARAPET_MIN_HEIGHT=3,PARAPET_MIN_AREA=30;
const FLAT_ROOFS=new Set([undefined,"flat"]);

export function ringArea(ring){
  let sum=0;
  for(let i=0;i<ring.length;i++){
    const [ax,az]=ring[i],[bx,bz]=ring[(i+1)%ring.length];
    sum+=ax*bz-bx*az;
  }
  return sum/2;
}

function inwardNormal([ax,az],[bx,bz],sign){
  const length=Math.hypot(bx-ax,bz-az)||1;
  return [sign*(bz-az)/length,-sign*(bx-ax)/length];
}

export function insetRing(ring,distance){
  const sign=Math.sign(ringArea(ring))||1,count=ring.length;
  return ring.map((p,i)=>{
    const [px,pz]=inwardNormal(ring[(i-1+count)%count],p,-sign),[qx,qz]=inwardNormal(p,ring[(i+1)%count],-sign);
    const [mx,mz]=[px+qx,pz+qz],length=Math.hypot(mx,mz);
    if(length<1e-9)return [p[0]+px*distance,p[1]+pz*distance];
    const reach=Math.min(MITRE_LIMIT,1/Math.max(1e-6,(mx*px+mz*pz)/length));
    return [p[0]+mx/length*distance*reach,p[1]+mz/length*distance*reach];
  });
}

export function parapetFor(solid,scale){
  if(solid.roof||!FLAT_ROOFS.has(solid.rs)||(solid.h-(solid.mh??0))/scale<PARAPET_MIN_HEIGHT)return null;
  const ring=solid.rings[0];
  if(Math.abs(ringArea(ring))/(scale*scale)<PARAPET_MIN_AREA)return null;
  const thickness=.25*scale,height=(solid.h/scale>40?1.2:.9)*scale;
  return {outer:ring,inner:insetRing(ring,thickness),base:solid.h,top:solid.h+height};
}

function segmentGap(x,z,[ax,az],[bx,bz]){
  const dx=bx-ax,dz=bz-az,span=dx*dx+dz*dz;
  const t=span?Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/span)):0;
  return Math.hypot(ax+t*dx-x,az+t*dz-z);
}

function boxOf(road,margin){
  const xs=road.line.map(p=>p[0]),zs=road.line.map(p=>p[1]),pad=road.w/2+margin;
  return [Math.min(...xs)-pad,Math.max(...xs)+pad,Math.min(...zs)-pad,Math.max(...zs)+pad];
}

function onOtherRoad(boxed,own,x,z,margin){
  return boxed.some(([r,[x0,x1,z0,z1]])=>!own.includes(r)&&x>=x0&&x<=x1&&z>=z0&&z<=z1&&r.line.some((p,i)=>i>0&&segmentGap(x,z,r.line[i-1],p)<r.w/2+margin));
}

const STRAIGHT=1e-9;

function corners(run){
  return run.filter((p,i)=>{
    if(i===0||i===run.length-1)return true;
    const [ax,az]=run[i-1],[bx,bz]=run[i+1];
    return Math.abs((p[0]-ax)*(bz-az)-(p[1]-az)*(bx-ax))>STRAIGHT*Math.hypot(bx-ax,bz-az);
  });
}

function samples(line,step){
  const points=[];
  for(let i=1;i<line.length;i++){
    const [ax,az]=line[i-1],[bx,bz]=line[i],count=Math.max(1,Math.ceil(Math.hypot(bx-ax,bz-az)/step));
    for(let k=i===1?0:1;k<=count;k++)points.push([ax+(bx-ax)*k/count,az+(bz-az)*k/count]);
  }
  return points;
}

export const onGround=r=>!r.t&&!r.b&&r.line.length>1;
const kerbable=r=>onGround(r)&&KERB_CLASSES.has(r.c);
const breaksKerb=r=>kerbable(r)||onGround(r)&&(isDriveway(r)||isBikeLane(r));

export function kerbRuns(roads,scale,inside=()=>true,only=roads,shapes=streetShapes(roads,scale)){
  const runs=[],margin=.3*scale,boxed=roads.filter(breaksKerb).map(r=>[r,boxOf(r,margin)]);
  for(const road of only.filter(r=>kerbable(r)&&shapes.has(r))){
    const {rows,joins}=shapes.get(road),own=[road,...joins];
    for(const side of ["right","left"]){
      let run=[];
      for(const [x,z] of samples(rows.map(row=>row[side]),KERB_STEP*scale)){
        if(inside(x,z)&&!onOtherRoad(boxed,own,x,z,margin)){run.push([x,z]);continue;}
        if(run.length>1)runs.push(corners(run));
        run=[];
      }
      if(run.length>1)runs.push(corners(run));
    }
  }
  return runs;
}

function openSpan([px,pz],[ux,uz],length,{x,z,nx,nz,half},depth){
  const ox=x-px,oz=z-pz,across=Math.abs(ux*nx+uz*nz),off=Math.abs(ox*uz-oz*ux);
  if(across>.5||off>depth)return null;
  const middle=ox*ux+oz*uz,from=Math.max(0,middle-half),to=Math.min(length,middle+half);
  return to>from?[from,to]:null;
}

export function kerbOpened(p,q,gaps,scale){
  const length=Math.hypot(q[0]-p[0],q[1]-p[1]),along=[(q[0]-p[0])/(length||1),(q[1]-p[1])/(length||1)];
  const spans=gaps.map(gap=>openSpan(p,along,length,gap,KERB_DEPTH*scale)).filter(Boolean).sort((a,b)=>a[0]-b[0]);
  if(!spans.length)return [[p,q]];
  const at=v=>v===0?p:v===length?q:[p[0]+along[0]*v,p[1]+along[1]*v],out=[];
  let from=0;
  for(const [a,b] of [...spans,[length,length]]){
    if(a-from>1e-6)out.push([at(from),at(a)]);
    from=Math.max(from,b);
  }
  return out;
}

export function treePit(tree,scale){
  const half=.75*scale;
  return [[tree.x-half,tree.z-half],[tree.x+half,tree.z-half],[tree.x+half,tree.z+half],[tree.x-half,tree.z+half]];
}
