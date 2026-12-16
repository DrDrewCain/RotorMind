function drain(steps){
  for(;;){const {value,done}=steps.next();if(done)return value;}
}

const CHUNK=256;

function* spreadSteps(values,nx,nz,reaches,pick){
  const spans=[];
  for(let dj=-nz;dj<=nz;dj++){
    let half=-1;
    while(half<nx&&reaches(half+1,Math.abs(dj)))half++;
    if(half>=0)spans.push([dj,half]);
  }
  const widths=new Set(spans.map(([,half])=>half)),widest=Math.max(...widths),rows=new Map([...widths].map(w=>[w,new Float64Array(values.length)]));
  let work=0;
  for(let j=0;j<nz;j++){
    const current=values.slice(j*nx,(j+1)*nx);
    for(let w=0;w<=widest;w++){
      for(let i=0;i<nx;i++){
        if(w>0){
          if(i-w>=0)current[i]=pick(current[i],values[j*nx+i-w]);
          if(i+w<nx)current[i]=pick(current[i],values[j*nx+i+w]);
        }
        if(++work>=CHUNK){yield {kind:"spread",count:work};work=0;}
      }
      if(widths.has(w))rows.get(w).set(current,j*nx);
    }
  }
  const out=new Float64Array(values.length);
  for(let j=0;j<nz;j++){
    for(let i=0;i<nx;i++){
      let v=values[j*nx+i];
      for(const [dj,half] of spans){
        const b=j+dj;
        if(b>=0&&b<nz)v=pick(v,rows.get(half)[b*nx+i]);
      }
      out[j*nx+i]=v;
      work+=spans.length;
      if(work>=CHUNK){yield {kind:"spread",count:work};work=0;}
    }
  }
  if(work)yield {kind:"spread",count:work};
  return out;
}

function fineView(values,fx,fz,fx0,fz0,step){
  const at=(x,z)=>{
    const i=Math.max(0,Math.min(fx-1,Math.round((x-fx0)/step))),j=Math.max(0,Math.min(fz-1,Math.round((z-fz0)/step)));
    return values[j*fx+i];
  };
  const along=(a,b)=>{
    const n=Math.max(1,Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)/(step/2)));
    let h=-Infinity;
    for(let s=0;s<=n;s++)h=Math.max(h,at(a.x+(b.x-a.x)*s/n,a.z+(b.z-a.z)*s/n));
    return h;
  };
  return {at,along};
}

const DIRECTIONS=[[1,0],[0,1],[1,1],[-1,1]];
const MOVE_DIRECTION=[[-1,-1],[0,-1],[1,-1],[-1,0],[0,0],[1,0],[-1,1],[0,1],[1,1]].map(([di,dj])=>{
  const own=DIRECTIONS.findIndex(([a,b])=>a===di&&b===dj);
  return own>=0?own:-1-DIRECTIONS.findIndex(([a,b])=>a===-di&&b===-dj);
});

function* coarseCeiling(space,nx,nz,x0,z0,cell){
  const roof=new Float64Array(nx*nz).fill(Infinity);
  if(!space.ceilingRule)return roof;
  const {allowed,radius,highest}=space.ceilingRule,roofs=new Float64Array(nx*nz);
  for(let j=0;j<nz;j++){
    for(let i=0;i<nx;i++){
      roofs[j*nx+i]=Math.max(0,space.roofAt(x0+i*cell,z0+j*cell,cell/2));
      if(i%32===31||i===nx-1)yield {kind:"sample",count:i%32+1};
    }
  }
  const near=yield* spreadSteps(roofs,nx,nz,(di,dj)=>cell*Math.hypot(di+1,dj+1)<=radius,Math.max);
  for(let c=0;c<roof.length;c++)roof[c]=Math.min(highest,allowed+near[c]);
  return roof;
}

export function* gridSteps(space,{x0,x1,z0,z1},cell,{wall=0,lift=0,fine=cell/4}={}){
  const fx=Math.ceil((x1-x0)/fine)+1,fz=Math.ceil((z1-z0)/fine)+1,raw=new Float64Array(fx*fz);
  for(let j=0;j<fz;j++){
    for(let i=0;i<fx;i++){
      const x=x0+i*fine,z=z0+j*fine;
      raw[j*fx+i]=space.inside(x,z)?space.height(x,z):Infinity;
      if(i%32===31||i===fx-1)yield {kind:"sample",count:i%32+1};
    }
  }
  const gap=(di,dj)=>fine*Math.hypot(Math.max(0,di-1),Math.max(0,dj-1));
  const walled=yield* spreadSteps(raw,fx,fz,(di,dj)=>gap(di,dj)<Math.max(wall,Number.EPSILON),Math.max);
  const view=fineView(lift>0?walled.map(v=>v+lift):walled,fx,fz,x0,z0,fine);
  const nx=Math.ceil((x1-x0)/cell)+1,nz=Math.ceil((z1-z0)/cell)+1,top=new Float64Array(nx*nz),edge=new Float64Array(nx*nz*4).fill(Infinity);
  const centre=(i,j)=>({x:x0+i*cell,z:z0+j*cell});
  for(let j=0;j<nz;j++){
    for(let i=0;i<nx;i++){
      top[j*nx+i]=view.at(x0+i*cell,z0+j*cell);
      DIRECTIONS.forEach(([di,dj],d)=>{
        const a=i+di,b=j+dj;
        if(a>=0&&b>=0&&a<nx&&b<nz)edge[(j*nx+i)*4+d]=view.along(centre(i,j),centre(a,b));
      });
      if(i%8===7||i===nx-1)yield {kind:"edge",count:i%8+1};
    }
  }
  const roof=yield* coarseCeiling(space,nx,nz,x0,z0,cell);
  const cellOf=(x,z)=>[Math.max(0,Math.min(nx-1,Math.round((x-x0)/cell))),Math.max(0,Math.min(nz-1,Math.round((z-z0)/cell)))];
  const edgeTop=(i,j,di,dj)=>{
    const d=MOVE_DIRECTION[(dj+1)*3+di+1],own=d>=0;
    return own?edge[(j*nx+i)*4+d]:edge[((j+dj)*nx+i+di)*4-d-1];
  };
  const roofAlong=(a,b)=>{
    const n=Math.max(1,Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)/(cell/4)));
    let c=Infinity;
    for(let s=0;s<=n;s++){const [i,j]=cellOf(a.x+(b.x-a.x)*s/n,a.z+(b.z-a.z)*s/n);c=Math.min(c,roof[j*nx+i]);}
    return c;
  };
  return {nx,nz,x0,z0,cell,top,roof,edgeTop,cellOf,centre,topAt:view.at,topAlong:view.along,roofAlong};
}

export function heightGrid(space,box,cell,options={}){
  return drain(gridSteps(space,box,cell,options));
}

function rates(prices,measure){
  const per=part=>measure==="seconds"?1/part.speed:part.watts/part.speed;
  return {level:per(prices.level)*prices.metresPerUnit,up:per(prices.up)*prices.metresPerUnit,down:per(prices.down)*prices.metresPerUnit};
}

export function pathCost(points,prices){
  const m=prices.metresPerUnit;
  let seconds=0,joules=0,climb=0,cruise=0,descent=0;
  for(let k=1;k<points.length;k++){
    const a=points[k-1],b=points[k],h=Math.hypot(b.x-a.x,b.z-a.z)*m,v=(b.y-a.y)*m;
    cruise+=h;seconds+=h/prices.level.speed;joules+=h*prices.level.watts/prices.level.speed;
    if(v>0){climb+=v;seconds+=v/prices.up.speed;joules+=v*prices.up.watts/prices.up.speed;}
    if(v<0){descent-=v;seconds-=v/prices.down.speed;joules-=v*prices.down.watts/prices.down.speed;}
  }
  return {seconds,joules,climb,cruise,descent};
}

function segmentSeconds(length,v0,v1,top,a,b){
  const rise=(top*top-v0*v0)/(2*a),fall=(top*top-v1*v1)/(2*b);
  if(rise+fall<=length)return (top-v0)/a+(top-v1)/b+(length-rise-fall)/top;
  const peak=Math.sqrt(Math.max(v0*v0,v1*v1,(2*a*b*length+b*v0*v0+a*v1*v1)/(a+b)));
  return (peak-v0)/a+(peak-v1)/b;
}

function runSeconds(run,top,a,b){
  const lengths=run.slice(1).map((p,k)=>Math.hypot(p.x-run[k].x,p.z-run[k].z));
  const speeds=run.map((p,k)=>{
    if(k===0||k===run.length-1)return 0;
    const u=[p.x-run[k-1].x,p.z-run[k-1].z],w=[run[k+1].x-p.x,run[k+1].z-p.z];
    return top*Math.max(0,(u[0]*w[0]+u[1]*w[1])/(Math.hypot(...u)*Math.hypot(...w)));
  });
  for(let k=speeds.length-2;k>=0;k--)speeds[k]=Math.min(speeds[k],Math.sqrt(speeds[k+1]**2+2*b*lengths[k]));
  for(let k=1;k<speeds.length;k++)speeds[k]=Math.min(speeds[k],Math.sqrt(speeds[k-1]**2+2*a*lengths[k-1]));
  const turns=speeds.slice(1,-1).filter(v=>v<top*Math.cos(20*Math.PI/180)).length;
  return {seconds:lengths.reduce((t,l,k)=>t+segmentSeconds(l,speeds[k],speeds[k+1],top,a,b),0),turns};
}

export function flownCost(points,prices,{speedUp,braking}){
  const m=prices.metresPerUnit,metres=points.map(p=>({x:p.x*m,y:p.y*m,z:p.z*m}));
  let seconds=0,joules=0,turns=0,run=[];
  const flush=()=>{
    if(run.length>1){
      const flown=runSeconds(run,prices.level.speed,speedUp,braking);
      seconds+=flown.seconds;joules+=flown.seconds*prices.level.watts;turns+=flown.turns;
    }
    run=[];
  };
  for(let k=1;k<metres.length;k++){
    const a=metres[k-1],b=metres[k],flat=Math.hypot(b.x-a.x,b.z-a.z)>1e-9,v=b.y-a.y;
    if(flat){if(!run.length)run.push(a);run.push(b);}
    else flush();
    if(Math.abs(v)>1e-9){
      const part=v>0?prices.up:prices.down,t=Math.abs(v)/part.speed;
      seconds+=t;joules+=t*part.watts;
    }
  }
  flush();
  return {seconds,joules,wh:joules/3600,turns};
}

export function steppedLine(grid,from,to,{levels,floor=0,ceiling}){
  const n=Math.max(1,Math.ceil(Math.hypot(to.x-from.x,to.z-from.z)/(grid.cell/8)));
  const at=k=>({x:from.x+(to.x-from.x)*k/n,z:from.z+(to.z-from.z)*k/n});
  const up=y=>Math.ceil(y/levels-1e-9)*levels,down=y=>Math.floor(y/levels+1e-9)*levels;
  const need=[],allowed=[];
  for(let k=0;k<n;k++){
    need.push(Math.max(floor,up(grid.topAlong(at(k),at(k+1)))));
    allowed.push(down(Math.min(ceiling,grid.roofAlong(at(k),at(k+1)))));
  }
  const points=[from];
  let level=from.y;
  for(let k=0;k<n;){
    let low=need[k],high=allowed[k],j=k+1;
    if(low>high)return null;
    while(j<n&&Math.max(low,need[j])<=Math.min(high,allowed[j])){low=Math.max(low,need[j]);high=Math.min(high,allowed[j]);j++;}
    const next=Math.min(high,Math.max(low,level)),a=at(k);
    points.push({x:a.x,y:level,z:a.z},{x:a.x,y:next,z:a.z});
    level=next;k=j;
  }
  points.push({x:to.x,y:level,z:to.z},to);
  return {path:points.filter((q,k)=>k===0||Math.hypot(q.x-points[k-1].x,q.y-points[k-1].y,q.z-points[k-1].z)>1e-9)};
}

export function overTheTop(from,to,cruise){
  return [from,{x:from.x,y:cruise,z:from.z},{x:to.x,y:cruise,z:to.z},to];
}

function heap(){
  let keys=new Float64Array(1024),values=new Int32Array(1024),size=0;
  return {
    get size(){return size;},
    push(key,value){
      if(size===keys.length){const k=new Float64Array(size*2),v=new Int32Array(size*2);k.set(keys);v.set(values);keys=k;values=v;}
      let i=size++;
      while(i>0){const p=(i-1)>>1;if(keys[p]<=key)break;keys[i]=keys[p];values[i]=values[p];i=p;}
      keys[i]=key;values[i]=value;
    },
    pop(){
      const value=values[0],key=keys[--size],last=values[size];
      let i=0;
      for(;;){
        let c=2*i+1;
        if(c>=size)break;
        if(c+1<size&&keys[c+1]<keys[c])c++;
        if(keys[c]>=key)break;
        keys[i]=keys[c];values[i]=values[c];i=c;
      }
      keys[i]=key;values[i]=last;
      return value;
    }
  };
}

function clearAt(grid,a,b,y){
  return grid.topAlong(a,b)<=y+1e-9&&grid.roofAlong(a,b)>=y-1e-9;
}

function smooth(grid,points){
  const out=[points[0]];
  let k=0;
  while(k<points.length-1){
    let far=k+1;
    for(let n=points.length-1;n>k+1;n--){
      const level=points.slice(k,n+1).every(p=>Math.abs(p.y-points[k].y)<1e-9);
      if(level&&clearAt(grid,points[k],points[n],points[k].y)){far=n;break;}
    }
    out.push(points[far]);
    k=far;
  }
  return out;
}

const EVERY=16;
export const WORK_WEIGHTS=Object.freeze({node:1,edge:.75,sample:.08,spread:.015});

export function* searchSteps(grid,from,to,prices,measure,{levels,ceiling,floor=0}){
  const r=rates(prices,measure),nl=Math.floor(ceiling/levels)+1,{nx,nz,top,roof}=grid;
  const [si,sj]=grid.cellOf(from.x,from.z),[gi,gj]=grid.cellOf(to.x,to.z);
  const cap=c=>Math.min(ceiling,roof[c]);
  const startAt=grid.centre(si,sj),goalAt=grid.centre(gi,gj);
  const ks=Math.ceil(Math.max(from.y,floor,grid.topAlong(from,startAt))/levels-1e-9),goalTop=Math.max(floor,grid.topAlong(goalAt,to));
  if(ks>=nl||ks*levels>cap(sj*nx+si)+1e-9)return {path:null,cost:null,expanded:0};
  const id=(i,j,k)=>(j*nx+i)*nl+k,count=nx*nz*nl,goal=count;
  const g=new Float64Array(count+1).fill(Infinity),parent=new Int32Array(count+1).fill(-1),closed=new Uint8Array(count+1);
  const vertical=(y0,y1)=>y1>y0?(y1-y0)*r.up:(y0-y1)*r.down;
  const guess=(i,j,k)=>{const c=grid.centre(i,j);return Math.hypot(c.x-goalAt.x,c.z-goalAt.z)*r.level+vertical(k*levels,to.y);};
  const start=id(si,sj,ks);
  g[start]=vertical(from.y,ks*levels)+Math.hypot(startAt.x-from.x,startAt.z-from.z)*r.level;
  const open=heap();
  open.push(g[start]+guess(si,sj,ks),start);
  const moves=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
  let expanded=0;
  while(open.size){
    const node=open.pop();
    if(closed[node])continue;
    closed[node]=1;
    if(node===goal)break;
    if(++expanded%EVERY===0)yield {kind:"node",count:EVERY};
    const k=node%nl,cellIndex=(node-k)/nl,i=cellIndex%nx,j=(cellIndex-i)/nx,y=k*levels;
    const relax=(next,cost,estimate)=>{
      if(closed[next]||g[node]+cost>=g[next])return;
      g[next]=g[node]+cost;parent[next]=node;open.push(g[next]+estimate,next);
    };
    if(i===gi&&j===gj&&y>=goalTop-1e-9)relax(goal,vertical(y,to.y)+Math.hypot(to.x-goalAt.x,to.z-goalAt.z)*r.level,0);
    if(y>=floor-1e-9)for(const [di,dj] of moves){
      const a=i+di,b=j+dj;
      if(a<0||b<0||a>=nx||b>=nz)continue;
      const c=b*nx+a;
      if(grid.edgeTop(i,j,di,dj)>y+1e-9||cap(c)<y-1e-9||cap(cellIndex)<y-1e-9)continue;
      relax(id(a,b,k),Math.hypot(di,dj)*grid.cell*r.level,guess(a,b,k));
    }
    if(k+1<nl&&(k+1)*levels<=cap(cellIndex)+1e-9)relax(id(i,j,k+1),levels*r.up,guess(i,j,k+1));
    if(k>0&&top[cellIndex]<=(k-1)*levels+1e-9)relax(id(i,j,k-1),levels*r.down,guess(i,j,k-1));
  }
  if(!Number.isFinite(g[goal]))return {path:null,cost:null,expanded};
  const cells=[];
  for(let n=parent[goal];n>=0;n=parent[n]){
    const k=n%nl,cellIndex=(n-k)/nl,i=cellIndex%nx,j=(cellIndex-i)/nx,c=grid.centre(i,j);
    cells.push({x:c.x,y:k*levels,z:c.z});
  }
  return {...finishPath(grid,from,to,cells.reverse(),prices),expanded,searched:g[goal]};
}

function rawPath(from,to,cells){
  const raw=[from,{x:from.x,y:cells[0].y,z:from.z},...cells,{x:to.x,y:cells.at(-1).y,z:to.z},to];
  return raw.filter((p,n)=>n===0||Math.hypot(p.x-raw[n-1].x,p.y-raw[n-1].y,p.z-raw[n-1].z)>1e-9);
}

function finishPath(grid,from,to,cells,prices){
  const raw=rawPath(from,to,cells),path=smooth(grid,raw);
  return {path,raw,cost:pathCost(path,prices)};
}

const HEADINGS=Object.freeze([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]]),SPEEDS_PER_CELL=2,AT_REST=0;

export function speedSteps(top,speedUp,cellMetres,perCell=SPEEDS_PER_CELL){
  const step=2*speedUp*cellMetres/perCell,kept=[top*top/2,top*top];
  for(let k=1;k*step<top*top;k++)if(kept.every(q=>Math.abs(q-k*step)>step/4))kept.push(k*step);
  return [0,...kept.sort((a,b)=>a-b).map(Math.sqrt)];
}

function flightStates(prices,{speedUp,braking},cellMetres){
  const top=prices.level.speed,speeds=speedSteps(top,speedUp,cellMetres),moving=speeds.length-1;
  const slots=1+HEADINGS.length*moving;
  const slot=(heading,step)=>step===0?AT_REST:1+heading*moving+step-1;
  const headingOf=s=>s===AT_REST?-1:Math.floor((s-1)/moving),speedOf=s=>s===AT_REST?0:speeds[(s-1)%moving+1];
  const cosOf=(a,b)=>(a[0]*b[0]+a[1]*b[1])/(Math.hypot(...a)*Math.hypot(...b));
  const cap=(s,direction)=>s===AT_REST?top:top*Math.max(0,cosOf(HEADINGS[headingOf(s)],direction));
  const reachable=(v0,v1,length)=>v1*v1<=v0*v0+2*speedUp*length+1e-9&&v1*v1>=v0*v0-2*braking*length-1e-9;
  const seconds=(length,v0,v1)=>segmentSeconds(length,v0,v1,top,speedUp,braking);
  return {speeds,slots,slot,speedOf,cap,reachable,seconds};
}

function layeredStates(size,layers){
  const cost=new Array(layers).fill(null),back=new Array(layers).fill(null),done=new Array(layers).fill(null),goal=size*layers;
  let goalCost=Infinity,goalBack=-1,goalDone=0;
  const layer=id=>{
    const k=Math.floor(id/size);
    if(!cost[k]){cost[k]=new Float64Array(size).fill(Infinity);back[k]=new Int32Array(size).fill(-1);done[k]=new Uint8Array(size);}
    return k;
  };
  return {
    goal,
    cost:id=>id===goal?goalCost:cost[layer(id)][id%size],
    back:id=>id===goal?goalBack:back[layer(id)][id%size],
    closed:id=>id===goal?goalDone===1:done[layer(id)][id%size]===1,
    close:id=>{if(id===goal)goalDone=1;else done[layer(id)][id%size]=1;},
    set:(id,value,from)=>{
      if(id===goal){goalCost=value;goalBack=from;return;}
      const k=layer(id);
      cost[k][id%size]=value;back[k][id%size]=from;
    }
  };
}

export function* turnSteps(grid,from,to,prices,measure,{levels,ceiling,floor=0,speedUp,braking}){
  const r=rates(prices,measure),m=prices.metresPerUnit,f=flightStates(prices,{speedUp,braking},grid.cell*m),per=measure==="seconds"?1:prices.level.watts,nh=f.slots;
  const nl=Math.floor(ceiling/levels)+1,{nx,nz,top,roof}=grid,plane=nx*nz;
  const [si,sj]=grid.cellOf(from.x,from.z),[gi,gj]=grid.cellOf(to.x,to.z);
  const cap=c=>Math.min(ceiling,roof[c]);
  const startAt=grid.centre(si,sj),goalAt=grid.centre(gi,gj);
  const ks=Math.ceil(Math.max(from.y,floor,grid.topAlong(from,startAt))/levels-1e-9),goalTop=Math.max(floor,grid.topAlong(goalAt,to));
  if(ks>=nl||ks*levels>cap(sj*nx+si)+1e-9)return {path:null,raw:null,cost:null,expanded:0};
  const states=layeredStates(plane*nh,nl),goal=states.goal;
  const id=(i,j,k,s)=>((k*nz+j)*nx+i)*nh+s;
  const vertical=(y0,y1)=>y1>y0?(y1-y0)*r.up:(y0-y1)*r.down;
  const guess=(i,j,k)=>{const c=grid.centre(i,j);return Math.hypot(c.x-goalAt.x,c.z-goalAt.z)*r.level+vertical(k*levels,to.y);};
  const level=(length,v0,v1)=>f.seconds(length,v0,v1)*per;
  const startHop=Math.hypot(startAt.x-from.x,startAt.z-from.z)*m,goalHop=[(to.x-goalAt.x)*m,(to.z-goalAt.z)*m],goalLength=Math.hypot(...goalHop);
  const start=id(si,sj,ks,AT_REST);
  states.set(start,vertical(from.y,ks*levels)+(startHop>1e-9?level(startHop,0,0):0),-1);
  const open=heap();
  open.push(states.cost(start)+guess(si,sj,ks),start);
  let expanded=0;
  while(open.size){
    const node=open.pop();
    if(states.closed(node))continue;
    states.close(node);
    if(node===goal)break;
    if(++expanded%EVERY===0)yield {kind:"node",count:EVERY};
    const s=node%nh,cellIndex=((node-s)/nh)%plane,k=Math.floor(node/(nh*plane)),i=cellIndex%nx,j=(cellIndex-i)/nx,y=k*levels,here=states.cost(node),v0=f.speedOf(s);
    const relax=(next,cost,estimate)=>{
      if(states.closed(next)||here+cost>=states.cost(next))return;
      states.set(next,here+cost,node);open.push(here+cost+estimate,next);
    };
    if(i===gi&&j===gj&&y>=goalTop-1e-9){
      const arrive=goalLength<=1e-9?(s===AT_REST?0:Infinity):(v0<=f.cap(s,goalHop)+1e-9&&f.reachable(v0,0,goalLength)?level(goalLength,v0,0):Infinity);
      if(Number.isFinite(arrive))relax(goal,arrive+vertical(y,to.y),0);
    }
    if(y>=floor-1e-9)HEADINGS.forEach((direction,d)=>{
      const [di,dj]=direction,a=i+di,b=j+dj;
      if(a<0||b<0||a>=nx||b>=nz||v0>f.cap(s,direction)+1e-9)return;
      if(grid.edgeTop(i,j,di,dj)>y+1e-9||cap(b*nx+a)<y-1e-9||cap(cellIndex)<y-1e-9)return;
      const length=Math.hypot(di,dj)*grid.cell*m,estimate=guess(a,b,k);
      f.speeds.forEach((v1,step)=>{if(f.reachable(v0,v1,length))relax(id(a,b,k,f.slot(d,step)),level(length,v0,v1),estimate);});
    });
    if(s!==AT_REST)continue;
    if(k+1<nl&&(k+1)*levels<=cap(cellIndex)+1e-9)relax(id(i,j,k+1,AT_REST),levels*r.up,guess(i,j,k+1));
    if(k>0&&top[cellIndex]<=(k-1)*levels+1e-9)relax(id(i,j,k-1,AT_REST),levels*r.down,guess(i,j,k-1));
  }
  if(!Number.isFinite(states.cost(goal)))return {path:null,raw:null,cost:null,expanded};
  const cells=[];
  for(let n=states.back(goal);n>=0;n=states.back(n)){
    const cellIndex=((n-n%nh)/nh)%plane,k=Math.floor(n/(nh*plane)),c=grid.centre(cellIndex%nx,Math.floor(cellIndex/nx));
    cells.push({x:c.x,y:k*levels,z:c.z});
  }
  cells.reverse();
  const raw=rawPath(from,to,cells),smoothed=smooth(grid,raw);
  const flown=p=>flownCost(p,prices,{speedUp,braking})[measure];
  const path=flown(smoothed)<=flown(raw)?smoothed:raw;
  return {path,raw,cost:pathCost(path,prices),expanded,searched:states.cost(goal)};
}

export function turnPath(grid,from,to,prices,measure,options){
  return drain(turnSteps(grid,from,to,prices,measure,options));
}

export function searchPath(grid,from,to,prices,measure,options){
  const began=performance.now(),found=drain(searchSteps(grid,from,to,prices,measure,options));
  return {...found,ms:performance.now()-began};
}

export function slicedSearch(space,box,cell,from,to,prices,measure,{units=2000,weights=WORK_WEIGHTS,wall=0,lift=0,...options}){
  const began=performance.now(),times=[];
  let slices=0,total=0,grid=null,found=null;
  const run=steps=>{
    for(;;){
      const sliceStart=performance.now();
      let done=0,step=steps.next();
      while(!step.done){
        done+=weights[step.value.kind]*step.value.count;
        if(done>=units)break;
        step=steps.next();
      }
      total+=done;slices++;times.push(performance.now()-sliceStart);
      if(step.done)return step.value;
    }
  };
  grid=run(gridSteps(space,box,cell,{wall,lift}));
  found=run(searchSteps(grid,from,to,prices,measure,options));
  return {...found,grid,slices,units:total,sliceMs:times,totalMs:performance.now()-began};
}
