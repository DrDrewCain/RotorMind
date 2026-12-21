// Use the exact six-face WebGL capture and pooling functions the fleet uses.
// A private browser context supplies extra observation poses for training.
const {chromium}=require("playwright");
const {mkdirSync,writeFileSync,existsSync}=require("node:fs");
const {join}=require("node:path");
const origin="http://127.0.0.1:"+Number(process.env.PORT||7476)+"/";
const directory=process.argv[2];
const full=process.env.FULL_RGB==="1";
const count=Number(process.env.VIEWS||64);
const maps=(process.env.CITIES||"Chicago,Tokyo,Paris,Seattle").split(",");

async function collect(browser,city){
  const file=join(directory,city+".rgb");
  const high=join(directory,city+".rgb64");
  if(existsSync(file)||(full&&existsSync(high)))throw Error("Dataset exists: "+file);
  const viewport={width:960,height:600};
  const context=await browser.newContext({viewport,recordVideo:{dir:join(directory,city),size:viewport}});
  const page=await context.newPage();
  try{
    await page.route("**/*",async route=>{
      const url=route.request().url();
      if(!url.startsWith(origin))return route.abort();
      if(!url.startsWith(origin+"?"))return route.continue();
      const response=await route.fetch();
      const source=await response.text();
      const body=source.replace("window.lab = lab;",'window.lab = lab; lab.cubeCamera=cubeCamera;')
        .replace("stepRobot(dt);","if(!window.capturing)stepRobot(dt);else return;");
      await route.fulfill({response,body});
    });
    page.on("pageerror",e=>console.error(e.message.slice(0,200)));
    await page.goto(origin+"?place="+encodeURIComponent(city)+"&weather=sim&look=43&model=off");
    await page.waitForFunction(name=>window.lab?.site?.city&&lab.site.place===name,city,{timeout:90000});
    await page.waitForTimeout(1500);
    const {samples,frames}=await page.evaluate(async ({n,full})=>{
      const {poolViews}=await import("/panorama.js");
      const {city,extent,seed}=lab.site;
      const [west,east,north,south]=extent;
      const capture=lab.cubeCamera(),random=lab.LW.rng(seed);
      const rows=[],frames=[];
      window.capturing=true;
      const progress=document.createElement("div");
      progress.style.cssText="position:fixed;top:20%;left:4%;padding:14px 22px;border-radius:14px;color:#76ffe0;background:#142029ed;font:16px monospace;z-index:20";
      document.body.append(progress);
      try{
        for(let i=0;i<n;i++){
          const x=west+(.08+.84*random())*(east-west),z=north+(.08+.84*random())*(south-north);
          const y=Math.max(0,city.roofAt(x,z,1))+(3+random()*25)*city.scale;
          const frame=await capture({x,y,z});
          const sample=poolViews(frame);
          if(full){
            const rgb=frame.filter((_,i)=>i%4!==3);
            let bytes="";
            for(let k=0;k<rgb.length;k+=8192)bytes+=String.fromCharCode(...rgb.subarray(k,k+8192));
            frames.push(btoa(bytes));
          }
          rows.push(Array.from(sample));
          progress.textContent="RotorMind v1 · "+lab.site.place+" · "+(i+1)+" / "+n+" panoramas";
        }
      }finally{window.capturing=false;}
      return {samples:rows,frames};
    },{n:count,full});
    const unique=new Set(samples.map(row=>Buffer.from(row).toString("base64"))).size;
    if(unique<count*.8||samples.some(row=>row.length!==1152))throw Error("Insufficient variation");
    if(full)writeFileSync(high,Buffer.concat(frames.map(f=>Buffer.from(f,"base64"))),{flag:"wx"});
    writeFileSync(file,Buffer.from(samples.flat()),{flag:"wx"});
    console.log(JSON.stringify({city,count,unique}));
  }finally{await context.close();}
}

async function main(){
  if(!directory||!Number.isInteger(count)||count<8||count>1024||maps.some(c=>!/^[A-Za-z ]+$/.test(c)))throw Error("Expected directory and 8–1024 views per map");
  mkdirSync(directory,{recursive:true});
  const browser=await chromium.launch({channel:"chrome",headless:true,args:["--use-angle=metal","--enable-gpu","--enable-unsafe-swiftshader","--mute-audio","--disable-background-networking"]});
  try{for(const city of maps)await collect(browser,city);}
  finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
