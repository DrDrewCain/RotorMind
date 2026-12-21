// @ts-check
import {loadMiniMac,brainReader} from "./minimac_web.js";
import {serveModel} from "./model_service.js";

const pin=/^minimac-edge:([a-f0-9]{64})$/.exec(self.name)?.[1];
const serve=serveModel({read:brainReader((url,options)=>fetch(url,options)),load:(read,report)=>loadMiniMac(read,report,{edge:self.name==="minimac-edge"||!!pin,pin}),post:message=>self.postMessage(message)});
self.onmessage=({data})=>{serve(data);};
