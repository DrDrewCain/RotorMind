// @ts-check
/** @typedef {[number,number]} Point */
/** @typedef {[number,number,number]} Plane */
/** @typedef {{share:number,tall:number,wide:number}} Rule */
/** @typedef {[Rule,readonly number[],string]} Style */
/** @typedef {{c:number,s:number,u:number,v:number,long:number,short:number,fill:number}} Frame */
/** @typedef {{ring:Point[],plane:Plane}} Face */
/** @typedef {{from:Point,to:Point,tops:[number,number][]}} Wall */
/** @typedef {{id:string|number,rings:Point[][],h:number,mh:number,k?:string,rs?:string,rh?:number,rm?:string,of?:string|number,parts?:unknown}} Solid */
/** @typedef {{kind:string,known:boolean,eave:number,top:number,colour:number,cover:number,rings:Point[][],faces:Face[],walls:Wall[],deck:Point[][]|null}} Roof */

const CLAY=[0xa4553a,0xb5654a,0x94492f,0xbd7350,0x8a4632],SLATE=[0x4a4f57,0x565b62,0x3f444b,0x62666b],SHINGLE=[0x5b534b,0x6d6258,0x4b4742,0x7a6c5d,0x55585c];
const ZINC=[0x7b858d,0x6d7780,0x8a939a],ASIA=[0x4b4f55,0x5b5f63,0x3e4147,0x6b4a3e,0x46586b],TIN=[0x8d9296,0x7c6f64,0x9a5a45,0x6c7a80],GREY=[0x7f8184,0x6c6f73,0x8e8f8c];
const COPPER=[0x6f9a86,0x7da491,0x648c7c];

/** @param {number} a @param {number} b @returns {Point} */
const pair=(a,b)=>[a,b];
/** @param {number} a @param {number} b @param {number} k @returns {Plane} */
const planeOf=(a,b,k)=>[a,b,k];

/** @type {(share:number,tall:number,wide:number)=>Rule} */
const rule=(share,tall,wide)=>({share,tall,wide});
const OLD=rule(.93,22,17),NONE=rule(0,0,0);
/** @type {Style} */
const AMERICA=[rule(.8,10,15),SHINGLE,"gabled"];
/** @type {[Style,string][]} */
const REGIONS=[
  [[OLD,[...CLAY,...SLATE],"gabled"],"amsterdam"],
  [[OLD,[...SLATE,...CLAY.slice(0,2)],"gabled"],"london"],
  [[rule(.93,28,17),ZINC,"mansard"],"paris"],
  [[OLD,CLAY,"gabled"],"berlin munich"],
  [[rule(.45,16,13),CLAY,"gabled"],"barcelona"],
  [[OLD,[...CLAY,...SLATE],"hipped"],"stockholm"],
  [[OLD,[...GREY,...TIN],"hipped"],"moscow kyiv"],
  [[rule(.62,10,12),ASIA,"gabled"],"tokyo osaka kyoto taipei"],
  [[rule(.55,9,12),ASIA,"hipped"],"seoul"],
  [[rule(.9,9,14),GREY,"gabled"],"beijing"],
  [[rule(.8,11,13),ASIA,"gabled"],"shanghai"],
  [[rule(.6,10,13),[...CLAY,...TIN],"hipped"],"bangkok kualalumpur nairobi"],
  [[rule(.7,12,13),CLAY,"gabled"],"singapore"],
  [[rule(.3,9,10),ASIA,"gabled"],"hongkong"],
  [[rule(.5,9,12),[...TIN,...CLAY],"gabled"],"mumbai"],
  [[rule(.8,9,14),CLAY,"gabled"],"saopaulo"],
  [[rule(.12,8,11),CLAY,"gabled"],"mexicocity"],
  [[NONE,CLAY,"gabled"],"cairo dubai"],
  [[rule(.5,8,16),CLAY,"hipped"],"lasvegas"],
  [[rule(.85,11,15),[...CLAY,...TIN],"hipped"],"sydney"],
  [[rule(.6,16,14),SLATE,"mansard"],"boston"],
  [[rule(.4,12,11),SHINGLE,"gabled"],"sanfrancisco"],
  [[OLD,CLAY,"hipped"],"rome venice istanbul lisbon porto madrid seville valencia bilbao florence naples bologna turin milan nice marseille dubrovnik ljubljana zagreb athens thessaloniki belgrade sofia bucharest"],
  [[OLD,[...CLAY,...SLATE.slice(0,1)],"gabled"],"vienna salzburg zurich geneva prague brno budapest bratislava warsaw krakow gdansk hamburg cologne frankfurt stuttgart dresden leipzig nuremberg brussels antwerp bruges rotterdam utrecht thehague strasbourg lyon toulouse"],
  [[OLD,[...SLATE,...CLAY.slice(0,2),...GREY.slice(0,1)],"gabled"],"copenhagen oslo gothenburg helsinki tallinn riga vilnius reykjavik"],
  [[OLD,SLATE,"gabled"],"edinburgh glasgow manchester liverpool birmingham bristol dublin belfast"],
  [[OLD,[...ZINC,...SLATE],"mansard"],"bordeaux montreal quebeccity"],
  [[rule(.04,8,10),CLAY,"gabled"],"marrakesh telaviv doha lima"],
  [[rule(.6,9,13),[...CLAY,...TIN],"gabled"],"bogota santiago buenosaires riodejaneiro havana"],
  [[rule(.8,11,15),[...CLAY,...TIN],"hipped"],"melbourne auckland capetown johannesburg"]
];
/** @type {Map<string,Style>} */
const STYLES=new Map();
for(const [style,names] of REGIONS)for(const name of names.split(" "))STYLES.set(name,style);

/** @type {ReadonlyMap<string,string>} */
const SHAPES=new Map(Object.entries({gabled:"gabled",hipped:"hipped",pyramidal:"pyramidal",skillion:"skillion",slanted:"skillion",gambrel:"gambrel",mansard:"mansard",
  quadruple_saltbox:"mansard",dome:"dome",onion:"dome",spherical:"dome",round:"round",cone:"pyramidal","half-hipped":"half",side_hipped:"half","hipped-and-gabled":"half",
  saltbox:"saltbox",double_saltbox:"gambrel",crosspitched:"gabled",many:"hipped"}));
const LEVEL=new Set(["office","commercial","hotel","hospital","parking","garage","garages","roof","construction","stadium","bridge","greenhouse","industrial","retail",
  "train_station","transportation","houseboat","carport","ruins","tower"]);
const RIMMED=new Set(["mansard","gambrel","hipped","half"]),STEEP_CITIES=new Set(["amsterdam","munich","london","berlin"]);
/** @type {Readonly<Record<string,number>>} */
const STEEPNESS={skillion:.35,gambrel:1.05,pyramidal:.9,dome:1,round:.6};
const MOST_RING_M2=4000,LEAST_WALL_M=.8,LEAST_SHORT_M=2.2,MOST_CORNERS=160,FAN_SIDES=32,RIM_SHARES=[1,.6,.35],LEAST_MAPPED_M=.5,LEAST_MAPPED_SHORT_M=1.2,EPS=1e-9;

export const ROOF_COVERS=Object.freeze(["tile","slate","metal"]);
const SLATES=new Set([...SLATE,...SHINGLE]),METALS=new Set([...ZINC,...TIN]);
/** @type {[string,number,readonly number[]][]} */
const COVERINGS=[["roof_tiles tile tiles clay",0,CLAY],["slate stone",1,SLATE],["tar_paper asphalt asphalt_shingle shingle bitumen wood",1,SHINGLE],
  ["metal metal_sheet zinc tin steel aluminium lead",2,ZINC],["copper",2,COPPER]];
/** @type {Map<string,{cover:number,palette:readonly number[]}>} */
const MAPPED_COVER=new Map();
for(const [names,cover,palette] of COVERINGS)for(const name of names.split(" "))MAPPED_COVER.set(name,{cover,palette});

/** @param {string} name */
const cityKey=name=>name.normalize("NFKD").toLowerCase().replace(/[^a-z]/g,"");

const CRC=Uint32Array.from({length:256},(_,n)=>{
  let c=n;
  for(let k=0;k<8;k++)c=c&1?0xedb88320^c>>>1:c>>>1;
  return c;
});

/** @param {string} text */
function checksum(text){
  let c=0xffffffff;
  for(const byte of new TextEncoder().encode(text))c=(CRC[(c^byte)&255]??0)^c>>>8;
  return (c^0xffffffff)>>>0;
}

/** @template T @param {readonly T[]} list @param {number} i @returns {T} */
function at(list,i){
  const found=list[(i%list.length+list.length)%list.length];
  if(found===undefined)throw Error("Empty list");
  return found;
}

/** @param {Point[]} ring */
const signed=ring=>ring.reduce((sum,[x,z],i)=>{const [u,v]=at(ring,i+1);return sum+x*v-u*z;},0)/2;
/** @param {Point} a @param {Point} b */
const gap=(a,b)=>Math.hypot(b[0]-a[0],b[1]-a[1]);
/** @param {Point} a @param {Point} b @param {Point} c */
const turn=(a,b,c)=>(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);

/** @param {Point[]} ring @returns {Frame|null} */
function frameOf(ring){
  /** @type {Frame|null} */
  let best=null;
  let least=Infinity;
  for(let i=0;i<ring.length;i++){
    const a=at(ring,i),b=at(ring,i+1),d=gap(a,b);
    if(d<.5)continue;
    const c=(b[0]-a[0])/d,s=(b[1]-a[1])/d;
    let u0=Infinity,u1=-Infinity,v0=Infinity,v1=-Infinity;
    for(const [x,z] of ring){
      const u=x*c+z*s,v=z*c-x*s;
      u0=Math.min(u0,u);u1=Math.max(u1,u);v0=Math.min(v0,v);v1=Math.max(v1,v);
    }
    const w=u1-u0,h=v1-v0;
    if(w*h>=least)continue;
    least=w*h;
    best=w<h?{c:-s,s:c,u:(v0+v1)/2,v:-(u0+u1)/2,long:h,short:w,fill:0}:{c,s,u:(u0+u1)/2,v:(v0+v1)/2,long:w,short:h,fill:0};
  }
  return best&&{...best,fill:Math.abs(signed(ring))/Math.max(least,1e-6)};
}

/** @param {Point[]} ring @param {number} near @returns {Point[]} */
function tidied(ring,near=.12){
  /** @type {Point[]} */
  const apart=[];
  for(const p of ring){
    const last=apart.at(-1);
    if(!last||gap(last,p)>near)apart.push(p);
  }
  while(apart.length>3&&gap(at(apart,0),at(apart,-1))<=near)apart.pop();
  const kept=apart.filter((b,i)=>{
    const a=at(apart,i-1),c=at(apart,i+1);
    return Math.abs(turn(a,b,c))>.004*gap(a,b)*gap(b,c);
  });
  return kept.length>2?kept:apart;
}

/** @param {Point[]} ring @param {boolean} hole @returns {Point[]} */
function outlineOf(ring,hole){
  const neat=tidied(ring);
  const grown=ring.some(p=>insideRings([neat],p[0],p[1])!==hole&&neat.every((a,i)=>edgeGap(p,a,at(neat,i+1))>1e-3));
  const kept=grown?ring:neat;
  return signed(kept)<0===hole?[...kept].reverse():kept;
}

/** @param {string} kind @param {number} long @param {number} short @returns {Plane[]} */
function shapePlanes(kind,long,short){
  const l=long/2,w=short/2;
  /** @type {Plane[]} */
  const sides=[[0,-1/w,1],[0,1/w,1]];
  if(kind==="hipped")return [...sides,[-1/w,0,l/w],[1/w,0,l/w]];
  if(kind==="half")return [...sides,[-1/w,0,l/w+.45],[1/w,0,l/w+.45]];
  if(kind==="pyramidal")return [...sides,[-1/l,0,1],[1/l,0,1]];
  if(kind==="skillion")return [[0,1/short,.5]];
  if(kind==="saltbox")return [[0,-1/(short*.3),.5/.3],[0,1/(short*.7),.5/.7]];
  if(kind==="gambrel")return [[0,-2.2/w,2.2],[0,2.2/w,2.2],[0,-.45/w,1],[0,.45/w,1]];
  if(kind==="mansard"){
    const e=Math.min(w*.45,1.9);
    return [[0,-1/e,w/e],[0,1/e,w/e],[-1/e,0,l/e],[1/e,0,l/e],[0,0,1]];
  }
  if(kind==="round")return [-1.1,-.75,-.4,0,.4,.75,1.1].map(t=>[0,-Math.tan(t)/w*.8,.2+.8/Math.cos(t)]);
  if(kind==="dome")return [[0,0,1],...[1.25,.95,.6,.3].flatMap(t=>Array.from({length:12},(_,i)=>{
    const a=i*Math.PI/6;
    return planeOf(-Math.cos(a)*Math.tan(t)/l,-Math.sin(a)*Math.tan(t)/w,1/Math.cos(t));
  }))];
  return sides;
}

/** @param {Point[]} ring @param {Frame} frame */
function domeSpread(ring,{c,s,u,v,long,short}){
  return ring.reduce((most,[x,z])=>Math.max(most,Math.hypot((x*c+z*s-u)/long*2,(z*c-x*s-v)/short*2)),1);
}

/** @param {Point[]} ring @returns {Plane[]|null} */
function fanPlanes(ring){
  if(ring.length>FAN_SIDES)return null;
  const area=signed(ring),mid=ring.reduce(([sx,sz],a,i)=>{
    const b=at(ring,i+1),k=(a[0]*b[1]-b[0]*a[1])/(6*area);
    return pair(sx+(a[0]+b[0])*k,sz+(a[1]+b[1])*k);
  },pair(0,0));
  return ring.map((p,i)=>{
    const q=at(ring,i+1),nx=q[1]-p[1],nz=p[0]-q[0],reach=nx*(mid[0]-p[0])+nz*(mid[1]-p[1]);
    return [nx/reach,nz/reach,-(nx*p[0]+nz*p[1])/reach];
  });
}

/** @param {string} kind @param {Point[]} ring @param {Frame} frame @param {boolean} convex @returns {Plane[]} */
function planesOver(kind,ring,frame,convex){
  const fan=kind==="pyramidal"&&convex?fanPlanes(ring):null;
  if(fan)return fan;
  const spread=kind==="dome"?domeSpread(ring,frame):1,{c,s,u,v}=frame;
  return shapePlanes(kind,frame.long*spread,frame.short*spread).map(([a,b,k])=>[a*c-b*s,a*s+b*c,k-a*u-b*v]);
}

/** @param {Point[]} ring */
function isConvex(ring){
  let total=0;
  for(let i=0;i<ring.length;i++){
    const a=at(ring,i-1),b=at(ring,i),c=at(ring,i+1),bend=turn(a,b,c);
    if(bend>EPS)return false;
    total+=Math.atan2(bend,(b[0]-a[0])*(c[0]-b[0])+(b[1]-a[1])*(c[1]-b[1]));
  }
  return Math.abs(total+2*Math.PI)<1e-3;
}

/** @param {Point} p @param {Point} a @param {Point} b @param {Point} c */
const within=(p,a,b,c)=>turn(a,b,p)<=EPS&&turn(b,c,p)<=EPS&&turn(c,a,p)<=EPS;

/** @param {Point[]} ring @returns {Point[][]|null} */
function earsOf(ring){
  const left=[...ring];
  /** @type {Point[][]} */
  const out=[];
  while(left.length>3){
    const i=left.findIndex((b,k)=>{
      const a=at(left,k-1),c=at(left,k+1);
      return turn(a,b,c)<-EPS&&!left.some(p=>p!==a&&p!==b&&p!==c&&within(p,a,b,c));
    });
    if(i<0)return null;
    out.push([at(left,i-1),at(left,i),at(left,i+1)]);
    left.splice(i,1);
  }
  return [...out,left];
}

/** @param {Point[]} ring @param {Plane} plane @returns {Point[]} */
function cut(ring,[a,b,k]){
  /** @type {Point[]} */
  const out=[];
  for(let i=0;i<ring.length;i++){
    const p=at(ring,i),q=at(ring,i+1),x=a*p[0]+b*p[1]+k,y=a*q[0]+b*q[1]+k;
    if(x>=-EPS)out.push(p);
    if((x>EPS&&y<-EPS)||(x<-EPS&&y>EPS)){
      const t=x/(x-y);
      out.push([p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])]);
    }
  }
  return out;
}

/** @param {Point[][]} pieces @param {Plane[]} planes @returns {{ring:Point[],plane:Plane}[]} */
function facesOver(pieces,planes){
  return planes.flatMap((plane,i)=>pieces.flatMap(piece=>{
    let ring=piece;
    for(let j=0;j<planes.length&&ring.length>2;j++)if(j!==i){
      const other=at(planes,j);
      ring=cut(ring,[other[0]-plane[0],other[1]-plane[1],other[2]-plane[2]]);
    }
    return ring.length>2&&Math.abs(signed(ring))>1e-5?[{ring,plane}]:[];
  }));
}

/** @param {Plane[]} planes @param {Point} a @param {Point} b @returns {[number,number][]} */
function topsAlong(planes,a,b){
  const stops=new Set([0,1]);
  /** @type {(plane:Plane,p:Point)=>number} */
  const value=(plane,p)=>plane[0]*p[0]+plane[1]*p[1]+plane[2];
  planes.forEach((x,i)=>{
    for(const y of planes.slice(0,i)){
      const m=value(x,a)-value(y,a),n=value(x,b)-value(y,b);
      if(m*n<0)stops.add(m/(m-n));
    }
  });
  const tops=[...stops].sort((p,q)=>p-q).map(t=>{
    /** @type {Point} */
    const p=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])];
    return pair(t,Math.min(...planes.map(plane=>value(plane,p))));
  });
  /** @type {[number,number][]} */
  const kept=[at(tops,0)];
  for(let i=1;i<tops.length-1;i++){
    const [t0,y0]=at(kept,-1),[t,y]=at(tops,i),[t1,y1]=at(tops,i+1);
    if(Math.abs(y0+(y1-y0)*(t-t0)/(t1-t0)-y)>1e-6)kept.push([t,y]);
  }
  return [...kept,at(tops,-1)];
}

/** @param {Point} p @param {Point} a @param {Point} b */
function edgeGap([x,z],[ax,az],[bx,bz]){
  const dx=bx-ax,dz=bz-az,t=Math.max(0,Math.min(1,((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz||1)));
  return Math.hypot(x-ax-t*dx,z-az-t*dz);
}

/** @param {Point} a @param {Point} b @param {Point} c @param {Point} e */
function segmentsGap(a,b,c,e){
  if(turn(a,b,c)*turn(a,b,e)<0&&turn(c,e,a)*turn(c,e,b)<0)return 0;
  return Math.min(edgeGap(a,c,e),edgeGap(b,c,e),edgeGap(c,a,b),edgeGap(e,a,b));
}

/** @param {Point[]} ring @param {number} d @returns {Point[]|null} */
function insetRing(ring,d){
  /** @type {Point[]} */
  const out=[];
  for(let i=0;i<ring.length;i++){
    const a=at(ring,i-1),b=at(ring,i),c=at(ring,i+1),x=gap(a,b),y=gap(b,c);
    if(Math.min(x,y)<.05)return null;
    const px=(b[1]-a[1])/x,pz=(a[0]-b[0])/x,qx=(c[1]-b[1])/y,qz=(b[0]-c[0])/y,k=1+px*qx+pz*qz;
    if(k<.25)return null;
    out.push([b[0]+d*(px+qx)/k,b[1]+d*(pz+qz)/k]);
  }
  const kept=ring.every((a,i)=>{
    const b=at(ring,i+1),c=at(out,i),e=at(out,i+1);
    return (b[0]-a[0])*(e[0]-c[0])+(b[1]-a[1])*(e[1]-c[1])>0;
  });
  return kept?out:null;
}

/** @param {Point[][]} rings @param {number} rise @returns {{faces:Face[],deck:Point[][]}|null} */
function rimOver(rings,rise){
  if(rings.reduce((n,r)=>n+r.length,0)>MOST_CORNERS)return null;
  for(const share of RIM_SHARES){
    const rim=rimAt(rings,Math.min(2.2,rise*.65)*share);
    if(rim)return rim;
  }
  return null;
}

/** @param {Point[][]} rings @param {number} d @returns {{faces:Face[],deck:Point[][]}|null} */
function rimAt(rings,d){
  const deck=rings.flatMap(ring=>{const inner=insetRing(ring,d);return inner?[inner]:[];});
  if(deck.length<rings.length||Math.abs(signed(at(deck,0)))<.3*Math.abs(signed(at(rings,0))))return null;
  const clear=deck.every(inner=>inner.every((p,j)=>rings.every(ring=>ring.every((a,i)=>segmentsGap(p,at(inner,j+1),a,at(ring,i+1))>=d-1e-6))));
  if(!clear)return null;
  const faces=rings.flatMap((ring,k)=>ring.map((a,i)=>{
    const b=at(ring,i+1),inner=at(deck,k),l=gap(a,b)*d,nx=(b[1]-a[1])/l,nz=(a[0]-b[0])/l;
    return {ring:[a,b,at(inner,i+1),at(inner,i)],plane:planeOf(nx,nz,-(nx*a[0]+nz*a[1]))};
  }));
  return {faces,deck};
}

/** @param {Solid} f @param {Point[][]} rings @param {number} tall @param {number} base @param {string} city */
function choiceFor(f,rings,tall,base,city){
  const mapped=SHAPES.get(f.rs??""),[limits,palette,habit]=STYLES.get(city)??AMERICA;
  if(tall<(mapped?LEAST_MAPPED_M:LEAST_SHORT_M)||f.rs==="flat"||f.parts)return null;
  if(!mapped&&(f.of!==undefined||base>.05||LEVEL.has(f.k??"")||tall>limits.tall))return null;
  const seed=checksum(String(f.id)),roll=/** @param {number} k */k=>(seed>>>k&1023)/1023;
  if(!mapped&&roll(3)>limits.share)return null;
  const outer=at(rings,0),frame=frameOf(outer);
  if(!frame||frame.short<(mapped?LEAST_MAPPED_SHORT_M:LEAST_SHORT_M))return null;
  const whole=frame.fill>=.74&&rings.length===1,kind=mapped?mappedKind(mapped,whole,rings.length>1):usualKind(habit,whole,city,frame,limits,tall,roll(12));
  if(!kind||kind==="ring"&&!mapped&&Math.abs(signed(outer))>MOST_RING_M2)return null;
  const rise=riseOf(kind,frame.short/2,tall,Boolean(mapped),city,roll(7)),given=Number(f.rh);
  return {kind,frame,known:Boolean(mapped),colour:at(palette,seed%palette.length),seed,rise:mapped&&given>.3?Math.min(given,tall):rise};
}

/** @param {string} kind @param {boolean} whole @param {boolean} holed */
function mappedKind(kind,whole,holed){
  if(whole)return kind;
  if(RIMMED.has(kind)||holed&&["gabled","pyramidal","saltbox"].includes(kind))return "ring";
  return holed?null:kind;
}

/** @param {string} habit @param {boolean} whole @param {string} city @param {Frame} frame @param {Rule} limits @param {number} tall @param {number} pick */
function usualKind(habit,whole,city,frame,limits,tall,pick){
  if(city==="paris"||!whole&&habit==="mansard")return "ring";
  if(!whole||frame.short>limits.wide)return null;
  if(habit==="mansard")return tall>7?"mansard":"gabled";
  if(pick<.72)return habit;
  return habit==="gabled"?"hipped":"gabled";
}

/** @param {string} kind @param {number} half @param {number} tall @param {boolean} known @param {string} city @param {number} pick */
function riseOf(kind,half,tall,known,city,pick){
  if(kind==="ring")return Math.min(3,.3*tall);
  const steep=STEEPNESS[kind]??(STEEP_CITIES.has(city)?.62+.35*pick:.38+.2*pick);
  const rise=kind==="mansard"?Math.min(2.8,.4*tall):half*steep*(kind==="skillion"?2:1);
  return Math.min(rise,.45*tall,known?30:9);
}

/** @param {string} kind @param {Point[][]} rings @param {Frame} frame @param {number} rise @returns {{faces:Face[],deck:Point[][]|null,planes:Plane[]}|null} */
function shapeOver(kind,rings,frame,rise){
  if(kind==="ring"){
    const rim=rimOver(rings,rise);
    return rim&&{...rim,planes:[]};
  }
  const outer=at(rings,0),convex=isConvex(outer),pieces=convex?[outer]:outer.length>MOST_CORNERS?null:earsOf(outer);
  if(!pieces)return null;
  const planes=planesOver(kind,outer,frame,convex),faces=facesOver(pieces,planes);
  const whole=Math.abs(signed(outer)),drawn=faces.reduce((sum,f)=>sum+Math.abs(signed(f.ring)),0);
  return Math.abs(drawn-whole)<=.005*whole?{faces,deck:null,planes}:null;
}

/** @param {Solid} f @param {number} colour @param {number} seed */
function coveringOf(f,colour,seed){
  const mapped=MAPPED_COVER.get(f.rm??""),cover=METALS.has(colour)?2:SLATES.has(colour)?1:0;
  if(!mapped||mapped.cover===cover&&f.rm!=="copper")return {cover,colour};
  return {cover:mapped.cover,colour:at(mapped.palette,seed%mapped.palette.length)};
}

/** @param {Solid} f @param {number} scale @param {string} city @returns {Roof|null} */
export function roofOf(f,scale,city){
  const tall=(f.h-f.mh)/scale,rough=f.rings.map(ring=>ring.map(([x,z])=>pair(x/scale,z/scale)));
  const choice=choiceFor(f,rough,tall,f.mh/scale,cityKey(city));
  if(!choice||!choice.known&&tall-choice.rise<LEAST_WALL_M)return null;
  const rings=rough.map((ring,i)=>outlineOf(ring,i>0));
  const shape=shapeOver(choice.kind,rings,choice.frame,choice.rise);
  if(!shape)return null;
  const rise=choice.rise*scale,eave=f.h-rise;
  /** @type {(p:Point)=>Point} */
  const placed=([x,z])=>[x*scale,z*scale];
  /** @type {(plane:Plane)=>Plane} */
  const lifted=([a,b,k])=>[a*rise/scale,b*rise/scale,eave+k*rise];
  const walls=rings.flatMap(ring=>ring.map((a,i)=>{
    const b=at(ring,i+1),tops=shape.planes.length?topsAlong(shape.planes,a,b):[pair(0,0),pair(1,0)];
    return {from:placed(a),to:placed(b),tops:tops.map(([t,y])=>pair(t,eave+Math.max(0,y)*rise))};
  }));
  return {kind:choice.kind,known:choice.known,eave,top:f.h,...coveringOf(f,choice.colour,choice.seed),rings:rings.map(r=>r.map(placed)),
    faces:shape.faces.map(({ring,plane})=>({ring:ring.map(placed),plane:lifted(plane)})),walls,deck:shape.deck&&shape.deck.map(r=>r.map(placed))};
}

/** @param {Point[]} ring @param {number} x @param {number} z */
const insideFace=(ring,x,z)=>ring.every((a,i)=>turn(a,at(ring,i+1),[x,z])<=1e-7);

/** @param {Point[][]} rings @param {number} x @param {number} z */
function insideRings(rings,x,z){
  let inside=false;
  for(const ring of rings)ring.forEach(([ax,az],i)=>{
    const [bx,bz]=at(ring,i+1);
    if(az>z!==bz>z&&x<(bx-ax)*(z-az)/(bz-az)+ax)inside=!inside;
  });
  return inside;
}

/** @param {Roof} roof @param {number} x @param {number} z @returns {number|null} */
export function roofHeight(roof,x,z){
  const face=roof.faces.find(f=>insideFace(f.ring,x,z));
  if(face)return face.plane[0]*x+face.plane[1]*z+face.plane[2];
  return roof.deck&&insideRings(roof.deck,x,z)?roof.top:null;
}
