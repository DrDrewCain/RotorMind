// @ts-check
// Mirrors train_flight.py. This readout never writes to the flight controller.
export const ACTIONS=Object.freeze(["hold","east","west","climb","descend","south","north"]);
const INPUTS=66,WIDTH=64,OUTPUTS=10;
const STRIDE=(INPUTS+1)*WIDTH+(WIDTH+1)*WIDTH+(WIDTH+1)*OUTPUTS;
export const FLIGHT_BYTES=STRIDE*2*4;
/** @typedef {{x:number,y:number,z:number}} Point */
/** @typedef {{position:number[],velocity:number[],target:number[]|null,charge:number,instruments:number[]}} Reading */
/** @typedef {{action:number,displacement:number[]}} Forecast */
/** @param {number} x */
const clip=x=>Math.max(-1,Math.min(1,x));
/** @param {number[]} v */
export function direction(v){
  const magnitude=v.map(Math.abs),peak=Math.max(...magnitude),axis=magnitude.indexOf(peak);
  return peak<.25?0:1+axis*2+Number(v[axis]<0);
}

/** @param {Reading} past @param {Reading} now @param {number} scale */
export function features(past,now,scale,motionOnly=false){
  if(!(scale>0&&scale<=1))throw Error("Invalid map scale");
  const p=now.position,v=now.velocity.map(x=>x/scale);
  const t=motionOnly?null:now.target;
  const s=motionOnly?[...now.instruments.slice(0,3),...Array(30).fill(0)]:now.instruments;
  const gap=p.map((x,i)=>t?(t[i]-x)/scale:0);
  const distance=Math.hypot(...gap),remaining=Math.hypot(gap[0],gap[2]),speed=Math.hypot(v[0],v[2]);
  const closing=(v[0]*gap[0]+v[2]*gap[2])/Math.max(.01,remaining);
  const input=[
    ...v.map(x=>x/10),...v.map((x,i)=>(x-past.velocity[i]/scale)/5),
    ...p.map((x,i)=>((x-past.position[i])/scale-v[i])/3),
    ...gap.map(x=>x/Math.max(.01,distance)),...gap.map(x=>Math.sign(x)*Math.log1p(Math.abs(x))/6),
    ...gap.map(x=>clip(x/10)),Number(!!t),Math.min(1,distance/30),motionOnly?0:p[1]/(scale*100),motionOnly?0:now.charge/100,
    scale,Number(!!t&&t.some((x,i)=>past.target&&Math.abs(x-past.target[i])>.01)),
    ...v.map((x,i)=>clip((x-s[i]/scale)/.75)),...s.slice(3,7),...v.map(x=>Math.abs(x)/10),
    speed/15,Math.min(1,remaining/10),closing/15,clip((remaining-speed*speed/10)/5),
    clip((Math.abs(gap[1])-v[1]*v[1]/10)/5),Number(remaining<.01),s[7]/3,...s.slice(8)
  ];
  if(input.length!==INPUTS||!input.every(Number.isFinite))throw Error("Invalid flight reading");
  return {input,v};
}

/** @param {ArrayBuffer} binary */
export function flightModel(binary,motionOnly=false){
  if(binary.byteLength!==FLIGHT_BYTES)throw Error("Unexpected flight weights size");
  const w=new Float32Array(binary);
  if(!w.every(Number.isFinite))throw Error("Non-finite flight weights");
  /** @param {Reading} past @param {Reading} current @param {number} scale @returns {Forecast} */
  return (past,current,scale)=>{
    const {input,v}=features(past,current,scale,motionOnly);
    // Rotate and reflect the horizontal axes, preserving vertical motion.
    const heading=Math.max(Math.abs(v[0]),Math.abs(v[2]))>=.25?v:input[49]>0?input.slice(46,49):input.slice(9,12);
    const axes=Math.abs(heading[0])<Math.abs(heading[2])?[2,1,0]:[0,1,2];
    const signs=axes.map(i=>i!==1&&heading[i]<0?-1:1);
    for(const start of [0,3,6,9,12,15,24,31,46]){
      const raw=input.slice(start,start+3);
      axes.forEach((axis,i)=>input[start+i]=raw[axis]*(start===31?1:signs[i]));
    }
    let offset=direction(v)===0?0:STRIDE;
    /** @param {number[]} x @param {number} count */
    function layer(x,count){
      const bias=offset+count*x.length,y=[];
      for(let row=0;row<count;row++){
        let value=w[bias+row];
        for(let j=0;j<x.length;j++)value+=x[j]*w[offset++];
        y.push(count===OUTPUTS?value:Math.max(0,value));
      }
      offset+=count;
      return y;
    }
    const output=layer(layer(layer(input,WIDTH),WIDTH),OUTPUTS),logits=output.slice(0,7);
    if(!output.every(Number.isFinite))throw Error("Invalid flight output");
    const local=logits.indexOf(Math.max(...logits)),axis=Math.floor((local-1)/2);
    const action=local===0?0:1+2*axes[axis]+Number((local%2?1:-1)*signs[axis]<0);
    const displacement=v.slice();
    axes.forEach((world,i)=>displacement[world]+=signs[i]*output[i+7]);
    return {action,displacement};
  };
}

/** @param {string} digest */
export async function loadFlight(digest,motionOnly=false){
  if(!/^[a-f0-9]{64}$/.test(digest))throw Error("Invalid flight digest");
  const response=await fetch("/flight.bin",{cache:"no-store"});
  if(!response.ok)throw Error("Flight weights unavailable");
  const binary=await response.arrayBuffer();
  const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",binary));
  if(Array.from(hash,x=>x.toString(16).padStart(2,"0")).join("")!==digest)throw Error("Flight weights mismatch");
  return flightModel(binary,motionOnly);
}

/**
 * @typedef {{point:Point,index:number,carrying:boolean,winch:{stage:string,t:number,down:number,up:number}|null}} Job
 * @typedef {{clock:number,watchSeconds:number,flightIntent?:number[][],scanning:boolean,stopped:boolean,poses:Point[],velocities:Point[],targets:Point[],errands:Job[],
 *   charge:(i:number)=>number,space:{site:{city?:{scale:number}}}}} Fleet
 */
/** @param {Point} p */
const xyz=p=>[p.x,p.y,p.z];

/** @param {Fleet} fleet @param {Point[]} old */
function readings(fleet,old,motionOnly=false){
  if(motionOnly){
    const velocities=fleet.velocities;
    return fleet.poses.map((p,i)=>({position:xyz(p),velocity:xyz(velocities[i]),
      target:null,charge:0,instruments:[...xyz(old[i]),...Array(30).fill(0)]}));
  }
  const jobs=new Map(fleet.errands.map(job=>[job.index,job])),targets=fleet.targets,v=fleet.velocities;
  return fleet.poses.map((p,i)=>{
    const job=jobs.get(i),w=job?.winch,t=job?.point??targets[i];
    return {position:xyz(p),velocity:xyz(v[i]),target:t?xyz(t):null,charge:fleet.charge(i),
      instruments:[...xyz(old[i]),w?(w.stage==="pickup"?1:-1)*w.t/(w.down+w.up):0,
        Number(!!targets[i]),Number(!!job),Number(!!job?.carrying),fleet.watchSeconds,Number(fleet.scanning)]};
  });
}

/** @param {ReturnType<typeof flightModel>} predict */
export function flightMonitor(predict,motionOnly=false){
  /** @type {Fleet|undefined} */
  let source;
  /** @type {Point[]|undefined} */
  let short;
  /** @type {Reading[]|undefined} */
  let previous;
  /** @type {Forecast[]|undefined} */
  let predictions;
  let next=0,idle=0;
  /** @type {{hit:boolean,near:boolean,moving:boolean,changed:boolean}[]} */
  const history=[];
  /** @param {Fleet} fleet */
  return fleet=>{
    const time=fleet.clock;
    if(source!==fleet||time<next-1.001||fleet.stopped||time>next+.05){
      if(source!==fleet||time<next-1.001)history.length=0;
      idle=0;previous=undefined;predictions=undefined;short=undefined;source=fleet;next=time+1;
      if(fleet.stopped)return "Paused";
      return "Gathering one-second samples";
    }
    if(time+1e-8<next){
      if(!short&&time+1e-8>=next-.15)short=fleet.velocities;
      return;
    }
    const now=readings(fleet,short??fleet.velocities,motionOnly),scale=fleet.space.site.city?.scale??1;
    if(!motionOnly){
      idle=now.some(r=>r.instruments[4])?0:Math.min(6,idle+1);
      const winches=now.map(r=>r.instruments[3]),busy=now.filter(r=>r.instruments[5]).length;
      const intent=fleet.flightIntent;
      for(const [i,r] of now.entries()){
        r.instruments.push(idle/6,busy/now.length,Math.max(...winches),Math.min(...winches),...(intent?.[i]??Array(20).fill(0)));
      }
    }
    short=undefined;next=time+1;
    const past=previous;
    previous=now;
    if(!past||past.length!==now.length){predictions=undefined;return;}
    const expected=predictions;
    predictions=now.map((r,i)=>predict(past[i],r,scale));
    if(!expected)return;
    for(const [i,r] of now.entries()){
      const action=direction(r.velocity.map(v=>v/scale));
      const error=r.position.map((x,k)=>(x-past[i].position[k])/scale-expected[i].displacement[k]);
      history.push({hit:action===expected[i].action,near:Math.hypot(...error)<=1,moving:action!==0,
        changed:action!==direction(past[i].velocity.map(v=>v/scale))});
    }
    if(history.length>600)history.splice(0,history.length-600);
    /** @param {typeof history} rows @param {"hit"|"near"} key */
    const rate=(rows,key)=>rows.length?(100*rows.filter(r=>r[key]).length/rows.length).toFixed(1)+"% ("+rows.length+")":"—";
    return ["Action       "+rate(history,"hit"),"Moving only  "+rate(history.filter(r=>r.moving),"hit"),
      "Changes      "+rate(history.filter(r=>r.changed),"hit"),"Within 1 m   "+rate(history,"near")].join("\n");
  };
}
