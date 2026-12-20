// Encode local JSON strings with the same validated MoE shards used in flight.
import {readFile} from "node:fs/promises";
import {join,resolve} from "node:path";
import {fileURLToPath} from "node:url";
import {loadMiniMac,manifestHash,tokenLimit} from "./minimac_web.js";

export async function encodeTexts(folder,texts,edge=false,pin=manifestHash){
  const net=await loadMiniMac(async name=>{
    const bytes=await readFile(join(folder,name));
    return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  },undefined,{edge,pin});
  const runs=[];
  let batch=[],size=0;
  async function flush(){
    const result=await net.forward(batch);
    for(const row of result.hidden)runs.push(Array.from(row));
    batch=[];size=0;
  }
  for(const text of texts){
    const ids=net.encode(text);
    if(ids.length>tokenLimit)throw Error("Input exceeds token budget");
    if(size+ids.length>tokenLimit)await flush();
    batch.push(ids.map(id=>net.embed(id)));
    size+=ids.length;
  }
  if(batch.length)await flush();
  return runs;
}
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  if(!process.argv[2])throw Error("Specify the MoE checkpoint directory");
  const chunks=[];
  for await(const chunk of process.stdin)chunks.push(chunk);
  const texts=JSON.parse(Buffer.concat(chunks).toString("utf8"));
  if(!Array.isArray(texts)||!texts.length||!texts.every(t=>typeof t==="string"))throw Error("Expected text list");
  const pin=process.argv[4]??manifestHash;
  const states=await encodeTexts(process.argv[2],texts,process.argv[3]==="edge",pin);
  console.log(JSON.stringify({manifestHash:pin,states}));
}
