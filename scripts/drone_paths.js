export function heightGrid(space,{x0,x1,z0,z1},cell){
  const nx=Math.ceil((x1-x0)/cell)+1,nz=Math.ceil((z1-z0)/cell)+1,top=new Float64Array(nx*nz);
  const offsets=[[0,0],[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5],[0,-.5],[0,.5],[-.5,0],[.5,0]];
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const x=x0+i*cell,z=z0+j*cell;
    top[j*nx+i]=offsets.reduce((h,[a,b])=>{
      const px=x+a*cell,pz=z+b*cell;
      return space.inside(px,pz)?Math.max(h,space.height(px,pz)):Infinity;
    },-Infinity);
  }
  const cellOf=(x,z)=>[Math.max(0,Math.min(nx-1,Math.round((x-x0)/cell))),Math.max(0,Math.min(nz-1,Math.round((z-z0)/cell)))];
  const topAt=(x,z)=>{const [i,j]=cellOf(x,z);return top[j*nx+i];};
  return {nx,nz,x0,z0,cell,top,cellOf,topAt,centre:(i,j)=>({x:x0+i*cell,z:z0+j*cell})};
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
  const steps=Math.max(1,Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)/(grid.cell/4)));
  for(let s=0;s<=steps;s++){
    const t=s/steps;
    if(grid.topAt(a.x+(b.x-a.x)*t,a.z+(b.z-a.z)*t)>y+1e-9)return false;
  }
  return true;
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

export function searchPath(grid,from,to,prices,measure,{levels,ceiling}){
  const began=performance.now(),r=rates(prices,measure),nl=Math.floor(ceiling/levels)+1,{nx,nz}=grid;
  const [si,sj]=grid.cellOf(from.x,from.z),[gi,gj]=grid.cellOf(to.x,to.z);
  const firstFree=(i,j,y)=>{const need=Math.max(y,grid.top[j*nx+i]);const k=Math.ceil(need/levels-1e-9);return k<nl?k:-1;};
  const ks=firstFree(si,sj,from.y);
  if(ks<0)return null;
  const id=(i,j,k)=>(j*nx+i)*nl+k,count=nx*nz*nl,goal=count;
  const g=new Float64Array(count+1).fill(Infinity),parent=new Int32Array(count+1).fill(-1),closed=new Uint8Array(count+1);
  const goalAt=grid.centre(gi,gj);
  const vertical=(y0,y1)=>y1>y0?(y1-y0)*r.up:(y0-y1)*r.down;
  const guess=(i,j,k)=>{const c=grid.centre(i,j);return Math.hypot(c.x-goalAt.x,c.z-goalAt.z)*r.level+vertical(k*levels,to.y);};
  const start=id(si,sj,ks),startAt=grid.centre(si,sj);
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
    expanded++;
    const k=node%nl,cellIndex=(node-k)/nl,i=cellIndex%nx,j=(cellIndex-i)/nx,y=k*levels;
    const relax=(next,cost,estimate)=>{
      if(closed[next]||g[node]+cost>=g[next])return;
      g[next]=g[node]+cost;parent[next]=node;open.push(g[next]+estimate,next);
    };
    if(i===gi&&j===gj)relax(goal,vertical(y,to.y)+Math.hypot(to.x-goalAt.x,to.z-goalAt.z)*r.level,0);
    for(const [di,dj] of moves){
      const a=i+di,b=j+dj;
      if(a<0||b<0||a>=nx||b>=nz||grid.top[b*nx+a]>y+1e-9)continue;
      if(di&&dj&&(grid.top[j*nx+a]>y+1e-9||grid.top[b*nx+i]>y+1e-9))continue;
      relax(id(a,b,k),Math.hypot(di,dj)*grid.cell*r.level,guess(a,b,k));
    }
    if(k+1<nl)relax(id(i,j,k+1),levels*r.up,guess(i,j,k+1));
    if(k>0&&grid.top[j*nx+i]<=(k-1)*levels+1e-9)relax(id(i,j,k-1),levels*r.down,guess(i,j,k-1));
  }
  if(!Number.isFinite(g[goal]))return {path:null,cost:null,expanded,ms:performance.now()-began};
  const cells=[];
  for(let n=parent[goal];n>=0;n=parent[n]){
    const k=n%nl,cellIndex=(n-k)/nl,i=cellIndex%nx,j=(cellIndex-i)/nx,c=grid.centre(i,j);
    cells.push({x:c.x,y:k*levels,z:c.z});
  }
  cells.reverse();
  const raw=[from,{x:from.x,y:cells[0].y,z:from.z},...cells,{x:to.x,y:cells.at(-1).y,z:to.z},to];
  const path=smooth(grid,raw.filter((p,n)=>n===0||Math.hypot(p.x-raw[n-1].x,p.y-raw[n-1].y,p.z-raw[n-1].z)>1e-9));
  return {path,cost:pathCost(path,prices),expanded,ms:performance.now()-began,searched:g[goal]};
}
