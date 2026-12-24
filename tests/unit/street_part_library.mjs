import {STREET_PARTS} from "../../scripts/street_parts.js";

const BOXES={separator:[1.8,.24,.95],symbol:[1.12,1.39,.004],ramp:[2.7,1.07,.15],apron:[6,1.4,.15],drain:[.9,.62,.15],cover:[.8,.8,.004]};
const names=new Set(Object.values(STREET_PARTS));

export const withoutStreetParts=manifest=>({...manifest,models:manifest.models.filter(m=>!names.has(m.name))});

export function withStreetParts(manifest){
  const plain=withoutStreetParts(manifest);
  return {...plain,models:[...plain.models,...Object.entries(STREET_PARTS).map(([kind,name])=>({name,family:"street",box:BOXES[kind],file:name+".json",far:{file:"far/"+name+".json"}}))]};
}
