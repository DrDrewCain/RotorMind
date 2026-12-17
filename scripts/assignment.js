// @ts-check
/** @typedef {{x:number,z:number}} Spot */

/** @param {Spot} a @param {Spot} b */
const distance=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z);

/** @param {number[][]} costs */
function largestFinite(costs){
  let top=0;
  for(const row of costs)for(const cost of row)if(Number.isFinite(cost))top=Math.max(top,cost);
  return top;
}

/** @param {number[][]} costs @param {number} top */
function bounded(costs,top){
  const ceiling=(top+1)*(costs.length+1)*4;
  return costs.map(row=>row.map(cost=>Number.isFinite(cost)?cost:ceiling));
}

/** @typedef {{u:Float64Array,v:Float64Array,owner:Int32Array,way:Int32Array,least:Float64Array,seen:Uint8Array}} Duals */

/** @param {number[][]} costs @param {Duals} duals @param {number} row */
function augment(costs,duals,row){
  const {u,v,owner,way,least,seen}=duals,columns=owner.length-1;
  owner[0]=row;least.fill(Infinity);seen.fill(0);
  let column=0;
  do{
    seen[column]=1;
    const from=owner[column],line=costs[from-1];
    let delta=Infinity,next=0;
    for(let j=1;j<=columns;j++){
      if(seen[j])continue;
      const reduced=line[j-1]-u[from]-v[j];
      if(reduced<least[j]){least[j]=reduced;way[j]=column;}
      if(least[j]<delta){delta=least[j];next=j;}
    }
    for(let j=0;j<=columns;j++){
      if(seen[j]){u[owner[j]]+=delta;v[j]-=delta;}
      else least[j]-=delta;
    }
    column=next;
  }while(owner[column]!==0);
  do{const previous=way[column];owner[column]=owner[previous];column=previous;}while(column);
}

/** @param {number[][]} costs @param {number} columns */
function hungarian(costs,columns){
  const rows=costs.length,size=columns+1;
  /** @type {Duals} */
  const duals={u:new Float64Array(rows+1),v:new Float64Array(size),owner:new Int32Array(size),way:new Int32Array(size),least:new Float64Array(size),seen:new Uint8Array(size)};
  for(let row=1;row<=rows;row++)augment(costs,duals,row);
  const taken=new Int32Array(rows),holder=new Int32Array(columns).fill(-1);
  for(let j=1;j<=columns;j++)if(duals.owner[j]){taken[duals.owner[j]-1]=j-1;holder[j-1]=duals.owner[j]-1;}
  return {taken,holder,u:duals.u,v:duals.v};
}

/** @typedef {{taken:Int32Array,holder:Int32Array}} Match */
/** @typedef {{tight:(row:number,column:number)=>boolean,zero:(column:number)=>boolean,fold:(taken:Int32Array,row:number)=>number}} Rules */
/** @typedef {{start:number,toStart:Int32Array,toFree:Int32Array,refill:number}} Route */

/** @param {Match} match @param {(row:number,column:number)=>boolean} tight @param {number} row @param {number[]} roots */
function backward(match,tight,row,roots){
  const {taken,holder}=match,next=new Int32Array(holder.length).fill(-2),queue=[...roots];
  for(const root of roots)next[root]=-1;
  for(let head=0;head<queue.length;head++){
    const goal=queue[head];
    for(let other=row+1;other<taken.length;other++){
      const from=taken[other];
      if(next[from]===-2&&tight(other,goal)){next[from]=goal;queue.push(from);}
    }
  }
  return next;
}

/** @param {Int32Array} holder */
function freeColumns(holder){
  const free=[];
  for(let column=0;column<holder.length;column++)if(holder[column]<0)free.push(column);
  return free;
}

/** @param {Match} match @param {Rules} rules @param {number} row @returns {Route} */
function routes(match,rules,row){
  const start=match.taken[row],toStart=backward(match,rules.tight,row,[start]);
  const toFree=backward(match,rules.tight,row,freeColumns(match.holder));
  const refill=rules.zero(start)?start:match.holder.findIndex((owner,column)=>owner>=0&&column!==start&&rules.zero(column)&&toStart[column]!==-2);
  return {start,toStart,toFree,refill};
}

/** @param {Match} match @param {Int32Array} next @param {number} mover @param {number} at */
function walk(match,next,mover,at){
  const {taken,holder}=match;
  for(;;){
    const displaced=holder[at];
    holder[at]=mover;taken[mover]=at;
    if(next[at]===-1)return;
    mover=displaced;at=next[at];
  }
}

/** @param {Match} match @param {Route} route @param {number} row @param {number} column */
function move(match,route,row,column){
  if(route.toStart[column]!==-2){walk(match,route.toStart,row,column);return;}
  walk(match,route.toFree,row,column);
  if(route.refill===route.start){match.holder[route.start]=-1;return;}
  const mover=match.holder[route.refill];
  match.holder[route.refill]=-1;
  walk(match,route.toStart,mover,route.toStart[route.refill]);
}

/** @param {Match} match @param {Rules} rules @param {Route} route @param {number} row @param {number} column @returns {Match|null} */
function attempt(match,rules,route,row,column){
  if(!rules.tight(row,column))return null;
  if(route.toStart[column]===-2&&(route.toFree[column]===-2||route.refill<0))return null;
  const trial={taken:match.taken.slice(),holder:match.holder.slice()};
  move(trial,route,row,column);
  return trial;
}

/** @param {Match} match @param {Rules} rules @param {number} row */
function chooseFor(match,rules,row){
  const route=routes(match,rules,row);
  let best=match,score=0,seen=false;
  for(let column=0;column<match.holder.length;column++){
    const trial=column===route.start?match:attempt(match,rules,route,row,column);
    if(!trial)continue;
    const value=rules.fold(trial.taken,row);
    if(!seen||value<score){best=trial;score=value;seen=true;}
  }
  return best;
}

/** @param {Match} match @param {Rules} rules */
function earliest(match,rules){
  let current=match;
  for(let row=0;row<match.taken.length;row++)current=chooseFor(current,rules,row);
  return current.taken;
}

/** @param {number[][]} costs @param {Float64Array} u @param {Float64Array} v @param {number} tolerance */
function tightness(costs,u,v,tolerance){
  /** @param {number} row @param {number} column */
  return (row,column)=>costs[row][column]-u[row+1]-v[column+1]<=tolerance;
}

/** @param {number[][]} raw @param {number[]} drones @param {number} pinned @param {number} pinnedCost @param {number} count */
function folding(raw,drones,pinned,pinnedCost,count){
  const rowOf=new Int32Array(count).fill(-1);
  drones.forEach((drone,row)=>{rowOf[drone]=row;});
  /** @param {Int32Array} taken @param {number} row */
  return (taken,row)=>{
    let sum=0;
    for(let drone=count-1;drone>=drones[row];drone--){
      const own=rowOf[drone];
      sum=(own<0?pinnedCost:raw[own][taken[own]])+sum;
    }
    return sum;
  };
}

/** @param {number} drones @param {number} spots @param {number} fixed */
function pinning(drones,spots,fixed){
  if(fixed<0||(fixed>=drones&&fixed>=spots))return {pinned:-1,barred:-1};
  if(fixed>=spots)throw new RangeError("The fixed drone has no point of its own");
  return {pinned:fixed<drones?fixed:-1,barred:fixed};
}

/** @param {Spot[]} poses @param {Spot[]} points @param {number} fixed */
function checked(poses,points,fixed){
  const {pinned,barred}=pinning(poses.length,points.length,fixed);
  const drones=poses.map((_,i)=>i).filter(i=>i!==pinned),spots=points.map((_,j)=>j).filter(j=>j!==barred);
  if(drones.length>spots.length)throw new RangeError("Fewer points than drones");
  return {pinned,drones,spots};
}

/** @template {Spot} P @param {Spot[]} poses @param {P[]} points @param {number} [fixed] @returns {P[]} */
export function fastAssign(poses,points,fixed=-1){
  const {pinned,drones,spots}=checked(poses,points,fixed);
  const choice=new Int32Array(poses.length).fill(pinned);
  if(drones.length){
    const raw=drones.map(i=>spots.map(j=>distance(poses[i],points[j]))),top=largestFinite(raw),tolerance=1e-9*(1+top);
    const costs=bounded(raw,top),{taken,holder,u,v}=hungarian(costs,spots.length);
    const pinnedCost=pinned<0?0:distance(poses[pinned],points[pinned]);
    /** @type {Rules} */
    const rules={tight:tightness(costs,u,v,tolerance),zero:column=>v[column+1]>=-tolerance,fold:folding(raw,drones,pinned,pinnedCost,poses.length)};
    earliest({taken,holder},rules).forEach((column,k)=>{choice[drones[k]]=spots[column];});
  }
  return poses.map((_,i)=>points[choice[i]]);
}

export const SMALL=8;

/** @template {Spot} P @param {Spot[]} poses @param {P[]} points @param {number} fixed @returns {P[]} */
function searchSmall(poses,points,fixed){
  const costs=poses.map(p=>points.map(q=>distance(p,q)));
  /** @type {Map<number,{cost:number,targets:P[]}>} */
  const memo=new Map();
  /** @param {number} i @param {number} used @returns {{cost:number,targets:P[]}} */
  function solve(i,used){
    if(i===poses.length)return {cost:0,targets:[]};
    const known=memo.get(used);
    if(known)return known;
    let best=null;
    for(let j=0;j<points.length;j++){
      if((used&(1<<j))||(i===fixed)!==(j===fixed))continue;
      const next=solve(i+1,used|(1<<j)),cost=costs[i][j]+next.cost;
      if(!best||cost<best.cost)best={cost,targets:[points[j],...next.targets]};
    }
    if(!best)throw new RangeError("No point left for drone "+i);
    memo.set(used,best);
    return best;
  }
  return solve(0,0).targets;
}

/** @template {Spot} P @param {Spot[]} poses @param {P[]} points @param {number} [fixed] @returns {P[]} */
export function assign(poses,points,fixed=-1){
  if(points.length>SMALL)return fastAssign(poses,points,fixed);
  checked(poses,points,fixed);
  return searchSmall(poses,points,fixed);
}
