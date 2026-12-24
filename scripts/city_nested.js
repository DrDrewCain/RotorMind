// @ts-check
/** @typedef {[number,number]} Point */
/** @typedef {{rings:Point[][],h:number,mh:number,hs?:string,roof?:{known:boolean,eave:number}|null}} Solid */
/** @typedef {{x0:number,x1:number,z0:number,z1:number,area:number,part:boolean}} Extent */
/** @typedef {(e:Extent,visit:(k:number)=>void)=>void} Near */

export const NESTED_SHARE=.9,SETBACK_SHARE=.98,KNOWN_REACH=.82;
const CELL=8,ROWS=24,EPS=1e-9,KNOWN=new Set(["tag","levels"]);

/** @param {Solid} f */
const isKnown=f=>f.hs!==undefined&&KNOWN.has(f.hs);
/** @param {Solid} f */
const isGuess=f=>f.hs==="estimate";

/** @param {Point[]} ring */
function ringArea(ring){
  let sum=0;
  for(let i=0,j=ring.length-1;i<ring.length;j=i++)sum+=ring[j][0]*ring[i][1]-ring[i][0]*ring[j][1];
  return Math.abs(sum)/2;
}

/** @param {Solid} f @param {boolean} part @returns {Extent} */
function extentOf(f,part){
  const outer=f.rings[0]??[];
  let x0=Infinity,x1=-Infinity,z0=Infinity,z1=-Infinity,area=ringArea(outer);
  for(let i=0;i<outer.length;i++){
    const x=outer[i][0],z=outer[i][1];
    if(x<x0)x0=x;
    if(x>x1)x1=x;
    if(z<z0)z0=z;
    if(z>z1)z1=z;
  }
  for(let i=1;i<f.rings.length;i++)area-=ringArea(f.rings[i]);
  return {x0,x1,z0,z1,area,part};
}

/** @param {Point[][]} rings @param {number} z @param {number[]} xs */
function crossings(rings,z,xs){
  xs.length=0;
  for(const ring of rings)for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const p=ring[j],q=ring[i];
    if((p[1]>z)===(q[1]>z))continue;
    const x=p[0]+(q[0]-p[0])*(z-p[1])/(q[1]-p[1]);
    let k=xs.length;
    for(;k>0&&xs[k-1]>x;k--)xs[k]=xs[k-1];
    xs[k]=x;
  }
  return xs;
}

/** @param {number[]} own @param {number[]} other */
function uncovered(own,other){
  let left=0;
  for(let i=0;i+1<own.length;i+=2){
    left+=own[i+1]-own[i];
    for(let j=0;j+1<other.length;j+=2)left-=Math.max(0,Math.min(own[i+1],other[j+1])-Math.max(own[i],other[j]));
  }
  return left;
}

/** @param {Extent} e @param {Extent} o @param {number} share */
function mayLieIn(e,o,share){
  const least=share*e.area,width=Math.min(e.x1,o.x1)-Math.max(e.x0,o.x0),depth=Math.min(e.z1,o.z1)-Math.max(e.z0,o.z0);
  return o.area>=least&&width>0&&depth>0&&width*depth>=least;
}

/** @type {[number[],number[]]} */
const row=[[],[]];

/** @param {Solid} f @param {Extent} e @param {Solid} g @param {Extent} o */
function liesIn(f,e,g,o){
  const share=e.part&&o.part&&isKnown(f)&&isKnown(g)?SETBACK_SHARE:NESTED_SHARE;
  if(!mayLieIn(e,o,share))return false;
  const step=(e.z1-e.z0)/ROWS;
  let spare=(1-share)*e.area/step+EPS;
  for(let k=0;k<ROWS&&spare>=0;k++){
    const z=e.z0+(k+.5)*step;
    spare-=uncovered(crossings(f.rings,z,row[0]),crossings(g.rings,z,row[1]));
  }
  return spare>=0;
}

/** @param {Solid} f @param {Extent} e @param {Solid} g @param {Extent} o */
function standsIn(f,e,g,o){
  if(g.mh>f.mh+EPS||g.h<=f.mh)return false;
  const guessed=isGuess(f)&&isKnown(g)&&g.h>=KNOWN_REACH*f.h;
  if(!guessed&&g.h<f.h-EPS||!liesIn(f,e,g,o))return false;
  return guessed||!g.roof?.known||g.roof.eave>=f.h-EPS||liesIn(g,o,f,e);
}

/** @param {number} v */
const cellOf=v=>Math.floor(v/CELL);

/** @param {Extent[]} extents @returns {Near} */
function gridOf(extents){
  let left=Infinity,right=-Infinity,top=Infinity,bottom=-Infinity;
  for(const e of extents){
    left=Math.min(left,cellOf(e.x0));right=Math.max(right,cellOf(e.x1));
    top=Math.min(top,cellOf(e.z0));bottom=Math.max(bottom,cellOf(e.z1));
  }
  const cols=right-left+1,cells=cols*(bottom-top+1);
  /** @type {(e:Extent,visit:(cell:number)=>void)=>void} */
  const over=(e,visit)=>{
    const i1=cellOf(e.x1)-left,j1=cellOf(e.z1)-top;
    for(let j=cellOf(e.z0)-top;j<=j1;j++)for(let i=cellOf(e.x0)-left;i<=i1;i++)visit(j*cols+i);
  };
  const ends=new Int32Array(cells+1);
  for(const e of extents)over(e,cell=>{ends[cell+1]++;});
  for(let k=1;k<ends.length;k++)ends[k]+=ends[k-1];
  const items=new Int32Array(ends[cells]),next=ends.slice();
  extents.forEach((e,k)=>over(e,cell=>{items[next[cell]++]=k;}));
  return (e,visit)=>over(e,cell=>{for(let t=ends[cell];t<ends[cell+1];t++)visit(items[t]);});
}

/** @template {Solid} T @param {readonly T[]} parts @param {readonly T[]} outlines @returns {Map<T,T>} */
export function holdersOf(parts,outlines){
  const measured=[...parts.map(f=>({f,e:extentOf(f,true)})),...outlines.map(f=>({f,e:extentOf(f,false)}))].filter(({e})=>e.area>0);
  const solids=measured.map(m=>m.f),extents=measured.map(m=>m.e);
  /** @type {Map<T,T>} */
  const holders=new Map();
  if(!solids.length)return holders;
  const near=gridOf(extents),seen=new Int32Array(solids.length).fill(-1);
  const inside=solids.map((f,i)=>{
    /** @type {number[]} */
    const found=[],e=extents[i];
    near(e,k=>{
      if(k===i||seen[k]===i)return;
      seen[k]=i;
      if(mayLieIn(e,extents[k],NESTED_SHARE)&&standsIn(f,e,solids[k],extents[k]))found.push(k);
    });
    return found;
  });
  /** @param {number} a @param {number} b */
  const before=(a,b)=>Number(isKnown(solids[b]))-Number(isKnown(solids[a]))||extents[b].area-extents[a].area||a-b;
  /** @type {Map<number,number|null>} */
  const settled=new Map();
  /** @param {number} i @returns {number|null} */
  const holderOf=i=>{
    const known=settled.get(i);
    if(known!==undefined)return known;
    settled.set(i,i);
    const holder=inside[i].filter(k=>!inside[k].includes(i)||before(k,i)<0).sort(before).find(k=>holderOf(k)===null)??null;
    settled.set(i,holder);
    return holder;
  };
  solids.forEach((f,i)=>{const k=inside[i].length?holderOf(i):null;if(k!==null)holders.set(f,solids[k]);});
  return holders;
}
