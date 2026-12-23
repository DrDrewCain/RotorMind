export const MATERIAL_SLOTS=Object.freeze({
  asphalt:{metres:4},paving:{metres:2},concrete:{metres:3},grass:{metres:3},roofing:{metres:3},bark:{metres:1},
  brick:{metres:1.6},plaster:{metres:2.5},metal:{metres:2},facade_glass:{metres:7},facade_masonry:{metres:7}
});
export const SLOT_PREFIX="city_";
const MAP_KINDS=["colour","normal","orm"];

export function slotMaps(manifest,tier="hero"){
  const entries=Array.isArray(manifest?.models)?manifest.models:[];
  const found={};
  for(const slot of Object.keys(MATERIAL_SLOTS)){
    const listed=entries.find(m=>m?.name===SLOT_PREFIX+slot)?.maps?.[tier];
    const maps={};
    for(const kind of MAP_KINDS){
      const file=listed?.[kind];
      if(file?.file===`maps/${SLOT_PREFIX}${slot}.${tier}.${kind}.png`&&typeof file.sha256==="string")maps[kind]="/models/"+file.file;
    }
    if(maps.colour)found[slot]=maps;
  }
  return found;
}

let library=null;

function loadTexture(T,url,colour){
  return new Promise(resolve=>new T.TextureLoader().load(url,texture=>{
    texture.wrapS=texture.wrapT=T.RepeatWrapping;
    texture.anisotropy=8;
    if(colour)texture.colorSpace=T.SRGBColorSpace;
    resolve(texture);
  },undefined,()=>resolve(null)));
}

async function loadSlots(T){
  const response=await fetch("/models/manifest.json").catch(()=>null);
  const manifest=response?.ok?await response.json().catch(()=>null):null;
  const slots={};
  for(const [slot,maps] of Object.entries(slotMaps(manifest))){
    const [colour,normal,orm]=await Promise.all(MAP_KINDS.map(kind=>maps[kind]?loadTexture(T,maps[kind],kind==="colour"):null));
    if(colour)slots[slot]={colour,normal,orm,metres:MATERIAL_SLOTS[slot].metres};
  }
  return slots;
}

export function materialSlots(T){
  library??=loadSlots(T).catch(()=>({}));
  return library;
}

export const PAINT_STRENGTH=.38;
const PAINT_PEAK=[.6,.2],LEMON=[40,70],OCHRE=40,CRIMSON=[345,12],BRICK=12;

export function paintRgb(rgb){
  const [r,g,b]=rgb,high=Math.max(r,g,b),span=high-Math.min(r,g,b);
  if(span<=PAINT_STRENGTH)return rgb;
  const sector=high===r?((g-b)/span+6)%6:high===g?(b-r)/span+2:(r-g)/span+4,mapped=sector*60;
  const hue=mapped>LEMON[0]&&mapped<=LEMON[1]?OCHRE:mapped>=CRIMSON[0]||mapped<CRIMSON[1]?BRICK:mapped;
  const peak=Math.min(high,PAINT_PEAK[0]+PAINT_PEAK[1]*(.2126*r+.7152*g+.0722*b));
  return [5,3,1].map(offset=>{
    const k=(offset+hue/60)%6;
    return peak-PAINT_STRENGTH*Math.max(0,Math.min(k,4-k,1));
  });
}
