// Isolated browser trials. The test clock runs the real fleet between
// assignments and waits for inference. This measures forecast quality,
// not response time at normal flight speed.
const {chromium}=require("playwright");
const {mkdirSync,writeFileSync,existsSync}=require("node:fs");
const {join}=require("node:path");
const {gzipSync}=require("node:zlib");
const origin="http://127.0.0.1:"+Number(process.env.PORT||7476)+"/";
const dir=process.argv[2];
const goal=Number(process.env.PAIRS||20);
const cities=(process.env.CITIES||"Chicago,Tokyo,London").split(",");
const seeds=(process.env.SEEDS||"11,29").split(",").map(Number);

// Save numeric inputs locally in the order received by the browser's online
// learner. The trace contains no pixels, model weights or visitor data.
function instrument(){
  const messages=[];
  const post=Worker.prototype.postMessage;
  Worker.prototype.postMessage=function(data,...rest){
    if(data?.type==="offer"&&data.kind==="drone"){
      messages.push({type:"offer",job:data.job,machine:data.machine,t:data.t,quote:data.quote,raw:data.inputs["raw B"]});
    }else if(data?.type==="hear"&&data.head==="hidden B + vision"){
      messages.push({type:"features",job:data.job,vector:Array.from(data.vector)});
    }else if(data?.type==="deliver"&&data.kind==="drone"&&data.teaches){
      messages.push({type:"deliver",job:data.job,outcome:data.outcome});
    }else if(data?.type==="drop")messages.push({type:"drop",job:data.job});
    return post.call(this,data,...rest);
  };
  window.trialMessages=messages;
}

function clock(html){
  // Only the intercepted response in this isolated context is changed.
  const edits=[
    ['stepRobot(dt);','if(window.trialRunning){trialTick();if(now-lastPaint<450)return;lastPaint=now;}'],
    ['world.start();\nrequestAnimationFrame(frame);',`let simulated=0,lastPaint=0;
    function trialTick(){
      if(!live||live.vision()?.busy||live.summary().passing||live.summary().waiting)return;
      const before=live.summary().offered;
      for(let i=0;i<180;i++){
        stepRobot(.025);
        simulated+=.1;
        if(live.summary().offered!==before)break;
      }
    }
    lab.trialSeconds=()=>simulated;
    world.start();
    requestAnimationFrame(frame);`],
  ];
  for(const [old,next] of edits){
    if(html.split(old).length!==2)throw Error("Simulator clock hook changed");
    html=html.replace(old,next);
  }
  return html;
}

async function run(browser,city,seed){
  const run=city+"-"+seed, file=join(dir,run+".json.gz");
  if(existsSync(file))throw Error("Output exists: "+file);
  const viewport={width:960,height:600};
  const context=await browser.newContext({viewport,timezoneId:"UTC",recordVideo:{dir:join(dir,run),size:viewport}});
  const page=await context.newPage(),errors=[];
  try{
    await page.addInitScript(instrument);
    await page.clock.setFixedTime(new Date("2026-06-15T13:00:00Z"));
    await page.route("**/*",async route=>{
      const url=route.request().url();
      if(!url.startsWith(origin))return route.abort();
      if(url.startsWith(origin+"?")||url===origin+"drone.js"){
        const response=await route.fetch();
        const source=await response.text();
        let body;
        if(url.startsWith(origin+"?"))body=clock(source);
        else{
          if(!source.includes("orderStreams(site);"))throw Error("Missing demand hook");
          body=source.replace("orderStreams(site);","orderStreams(site,"+seed+");");
        }
        return route.fulfill({response,body});
      }
      return route.continue();
    });
    page.on("response",r=>{if(!r.ok())console.log(run,new URL(r.url()).pathname,r.status());});
    page.on("pageerror",e=>errors.push(e.message));
    page.on("console",m=>{if(m.type()==="error")console.error(run,m.text().slice(0,600));});
    const query=new URLSearchParams({place:city,look:String(seed),weather:"sim",rate:"4",model:"on"});
    await page.goto(origin+"?"+query);
    await page.waitForFunction(()=>window.lab?.vision?.()&&lab.live().ready&&lab.model().experts===101,null,{timeout:120000});
    if(!await page.evaluate(name=>!!lab.site?.city&&lab.site.place===name,city))throw Error("Expected a mapped city: "+city);
    await page.click('[data-view="diagnostics"]');
    await page.evaluate(n=>{window.targetPairs=n;window.trialRunning=true;},goal);
    const until=Date.now()+360000;
    let printed=-1;
    let status;
    while(Date.now()<until){
      await page.waitForTimeout(1000);
      status=await page.evaluate(()=>{
        const vision=lab.vision(),live=lab.live(),seconds=lab.trialSeconds();
        if(vision.paired>=window.targetPairs||seconds>7200)window.trialRunning=false;
        return {vision,live,seconds,site:lab.site.place,layout:lab.site.seed,scale:lab.site.city.scale,model:lab.model()};
      });
      if(printed!==status.vision.frames){
        printed=status.vision.frames;
        const {active,...stats}=status.vision;
        console.log(run,Math.round(status.seconds),"s",JSON.stringify(stats));
      }
      if(errors.length||status.live.failed)throw Error(JSON.stringify({errors,status}));
      if(status.vision.paired>=goal||status.seconds>7200)break;
    }
    await page.evaluate(()=>{window.trialRunning=false;});
    await page.waitForFunction(()=>!lab.live().passing&&!lab.live().waiting&&!lab.vision().busy&&lab.live().lessons===lab.live().saved,null,{timeout:30000});
    const result=await page.evaluate(()=>({messages:window.trialMessages,vision:lab.vision(),live:lab.live(),seconds:lab.trialSeconds()}));
    const data={format:3,city,seed,goal,...status,...result};
    if(errors.length||data.live.failed||data.live.unkept||data.vision.paired<goal)throw Error("Incomplete trial: "+run);
    writeFileSync(file,gzipSync(JSON.stringify(data)),{flag:"wx"});
    await page.screenshot({path:join(dir,run+".png")});
    const {active,...stats}=data.vision;
    console.log(JSON.stringify({city,seed,seconds:data.seconds,...stats}));
  }catch(error){
    console.error(run,errors,await page.evaluate(()=>[window.lab?.live?.(),window.lab?.vision?.(),window.lab?.model?.(),window.lab?.trialSeconds?.()]).catch(()=>null));
    throw error;
  }finally{await context.close();}
}

async function main(){
  if(!dir||!Number.isInteger(goal)||!(goal>0&&goal<=35)||!seeds.every(Number.isSafeInteger)||cities.some(c=>!/^[a-zA-Z ]+$/.test(c)))throw Error("Expected output directory, cities, seeds and 1–35 pairs");
  mkdirSync(dir,{recursive:true});
  const browser=await chromium.launch({channel:"chrome",headless:true,args:["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist","--enable-unsafe-swiftshader","--disable-background-networking","--mute-audio"]});
  try{for(const seed of seeds)for(const city of cities)await run(browser,city,seed);}
  finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
