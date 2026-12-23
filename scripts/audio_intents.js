// @ts-check
// The first entry represents abstention. Indices are part of the trained format.
export const INTENTS=Object.freeze(["No command","Stop","Resume","Fly home","Survey",
  ...["red","blue","green","yellow","purple","orange"].map(c=>"Find the "+c+" parcel")]);

/** @param {(texts:string[])=>Promise<Float32Array[]>} hidden */
export async function commandStates(hidden){
  const result=[];
  for(let i=0;i<INTENTS.length;i+=6){
    const phrases=INTENTS.slice(i,i+6);
    const states=await hidden(phrases);
    if(states.length!==phrases.length||states.some(row=>row.length!==896||!row.every(Number.isFinite)))throw Error("Invalid ToroMind state");
    result.push(...states);
  }
  return result;
}
