// @ts-check
/** @typedef {{x:number,z:number}} Body */
/** @typedef {(x:number,z:number,reach:number,out:Body[])=>void} Lister */
/** @typedef {{way:unknown,pose:Body}} Mover */
/** @typedef {{life:{walkers:Mover[]}|null,poses:Body[]}} CityGround */

/** @param {Body[]} out @param {number} x @param {number} z @param {number} reach @param {number} bx @param {number} bz */
export function gather(out,x,z,reach,bx,bz){
  if(!Number.isFinite(bx)||!Number.isFinite(bz))return;
  const dx=bx-x,dz=bz-z;
  if(Math.abs(dx)>reach||Math.abs(dz)>reach||dx*dx+dz*dz>reach*reach)return;
  out.push({x:bx,z:bz});
}

/** @param {CityGround} ground @returns {Lister} */
export function cityBodies(ground){
  return (x,z,reach,out)=>{
    for(const walker of ground.life?.walkers??[])if(walker.way)gather(out,x,z,reach,walker.pose.x,walker.pose.z);
    for(const pose of ground.poses)gather(out,x,z,reach,pose.x,pose.z);
  };
}

/** @param {()=>Iterable<Lister|null|undefined>} sources */
export function groundBodies(sources){
  /** @param {number} [x] @param {number} [z] @param {number} [reach] @returns {Body[]} */
  return (x=Number.NaN,z=Number.NaN,reach=Infinity)=>{
    /** @type {Body[]} */
    const out=[];
    for(const lister of sources())lister?.(x,z,reach,out);
    return out;
  };
}
