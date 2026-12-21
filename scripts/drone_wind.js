import {flownCost,pathCost} from "./drone_paths.js";

const LEAST_HEADWAY=1;

function groundSpeed(direction,wind,cruise,topSpeed){
  const along=direction.x*wind.x+direction.z*wind.z,squared=wind.x**2+wind.y**2+wind.z**2;
  const room=along*along-squared+topSpeed*topSpeed;
  if(room<0)return 0;
  return Math.min(cruise,along+Math.sqrt(room));
}

function level(a,b,craft,state){
  const m=craft.metresPerUnit,length=Math.hypot(b.x-a.x,b.z-a.z)*m,direction={x:(b.x-a.x)*m/length,z:(b.z-a.z)*m/length};
  let s=0;
  while(s<length-1e-9){
    const k=s/length,wind=craft.windAt(a.x+(b.x-a.x)*k,a.y,a.z+(b.z-a.z)*k,state.t);
    const g=groundSpeed(direction,wind,craft.cruise,craft.topSpeed);
    if(g<LEAST_HEADWAY)return false;
    const dt=Math.min(craft.step,(length-s)/g),watts=craft.power({x:g*direction.x-wind.x,y:-wind.y,z:g*direction.z-wind.z});
    state.joules+=watts*dt;state.levelJoules+=watts*dt;state.levelSeconds+=dt;state.seconds+=dt;state.t+=dt;s+=g*dt;
  }
  return true;
}

function vertical(a,b,craft,state){
  const rise=(b.y-a.y)*craft.metresPerUnit,speed=rise>0?craft.climb:craft.descent,sign=Math.sign(rise),height=Math.abs(rise);
  let s=0;
  while(s<height-1e-9){
    const wind=craft.windAt(a.x,a.y+sign*s/craft.metresPerUnit,a.z,state.t),dt=Math.min(craft.step,(height-s)/speed);
    state.joules+=craft.power({x:-wind.x,y:sign*speed-wind.y,z:-wind.z})*dt;state.seconds+=dt;state.t+=dt;s+=speed*dt;
  }
}

function rampSeconds(path,craft){
  const speeds={metresPerUnit:craft.metresPerUnit,level:{speed:craft.cruise,watts:0},up:{speed:craft.climb,watts:0},down:{speed:craft.descent,watts:0}};
  return flownCost(path,speeds,craft).seconds-pathCost(path,speeds).seconds;
}

export function windCost(path,craft){
  const state={t:craft.start??0,seconds:0,joules:0,levelJoules:0,levelSeconds:0};
  for(let k=1;k<path.length;k++){
    const a=path[k-1],b=path[k];
    if(Math.hypot(b.x-a.x,b.z-a.z)>1e-9){
      if(!level(a,b,craft,state))return {seconds:Infinity,wh:Infinity};
      if(Math.abs(b.y-a.y)>1e-9)vertical({x:b.x,y:a.y,z:b.z},b,craft,state);
    }
    else if(Math.abs(b.y-a.y)>1e-9)vertical(a,b,craft,state);
  }
  const extra=rampSeconds(path,craft),average=state.levelSeconds>0?state.levelJoules/state.levelSeconds:0;
  const joules=state.joules+extra*average;
  return {seconds:state.seconds+extra,wh:joules/3600};
}
