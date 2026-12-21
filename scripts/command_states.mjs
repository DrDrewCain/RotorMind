// Read the actual quantized model. No substitute text model or network access.
import {readFile,writeFile} from "node:fs/promises";
import {join} from "node:path";
import {loadMiniMac,manifestHash} from "./minimac_web.js";
import {INTENTS,commandStates} from "./audio_intents.js";
const [directory,output,pin=manifestHash]=process.argv.slice(2);
if(!directory||!output)throw Error("Specify the browser checkpoint folder and a new output file");
const model=await loadMiniMac(async name=>Uint8Array.from(await readFile(join(directory,name))).buffer,undefined,{edge:true,pin});
const hidden=await commandStates(async phrases=>{
  const inputs=phrases.map(text=>model.encode(text).map(id=>model.embed(id)));
  return (await model.forward(inputs)).hidden;
});
await writeFile(output,JSON.stringify({manifestHash:pin,intents:INTENTS,states:hidden.map(row=>Array.from(row))}),{flag:"wx"});
