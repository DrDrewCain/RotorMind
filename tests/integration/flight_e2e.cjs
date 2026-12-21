// Local integration test. The microphone is a prerecorded WAV, never a device.
// Run scripts.world_lab --port 7478 --no-live-weather [--motion-only DIR], then
// node tests/integration/flight_e2e.cjs purple-parcel.wav OUT "New York" 7478
// Use a 16 kHz mono recording of "Find the purple parcel" with trailing silence.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {readFile,writeFile,mkdir} = require("node:fs/promises");
const {createHash} = require("node:crypto");
const {resolve,join} = require("node:path");

async function run() {
  const [file,folder,city="New York",port="7478"] = process.argv.slice(2);
  if (!file || !folder || !/^\d{4,5}$/.test(port)) throw Error("Specify WAV, output folder, optional city and port");
  const origin = "http://127.0.0.1:"+port+"/";
  const wav = resolve(file);
  const output = resolve(folder);
  const audio = await readFile(wav);
  assert.equal(audio.toString("ascii",8,12),"WAVE");
  await mkdir(output,{recursive:true});
  const browser = await chromium.launch({channel:"chrome",headless:true,args:[
    "--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream",
    "--use-file-for-fake-audio-capture="+wav+"%noloop","--mute-audio","--disable-background-networking"
  ]});
  const size = {width:1280,height:800};
  const context = await browser.newContext({viewport:size,recordVideo:{dir:output,size},serviceWorkers:"block"});
  const page = await context.newPage();
  const errors=[],posts=[],files=new Set();
  const result={city,fixture:createHash("sha256").update(audio).digest("hex"),errors,posts,pass:false};
  await context.route("**/*",route=>{
    const req=route.request();
    if (!req.url().startsWith(origin)) return route.abort();
    if (req.method()==="POST") posts.push(new URL(req.url()).pathname);
    return route.continue();
  });
  page.on("pageerror",err=>{errors.push(err.message);console.error(err.message)});
  page.on("response",response=>{
    const name=new URL(response.url()).pathname;
    if(response.ok()) files.add(name);
    else if(name!=="/favicon.ico")console.warn(name,response.status());
  });
  const capture=()=>page.evaluate(()=>({
    motionOnly:document.documentElement.dataset.motionOnly==="1",
    mission:document.querySelector("#mission")?.textContent,detail:document.querySelector("#flightDetail")?.textContent,
    camera:document.querySelector("#cameraStatus")?.textContent,flight:document.querySelector("#flightStats")?.textContent,
    draft:document.querySelector("#instruction")?.value,notice:document.querySelector("#notice")?.textContent,
    events:JSON.parse(document.querySelector("#flightLog")?.textContent||"[]").filter(row=>["command","scan","confirmed","delivered","lost"].includes(row.event)).map(({event,command,expected,observed,consecutive,drone,id})=>({event,command,expected,observed,consecutive,drone,id})),
    site:window.lab?.site?.place,seed:window.lab?.site?.seed,model:window.lab?.model?.(),live:window.lab?.live?.(),
    vision:window.lab?.vision?.(),decisions:window.lab?.decisions?.(),sensors:window.lab?.senses?.()
  }));
  async function waitFor(check,limit=90000) {
    await page.waitForFunction(check,undefined,{polling:300,timeout:limit});
  }
  async function stage(name) {
    const current=result[name]=await capture();
    console.log(name,current.mission,current.draft,current.live?.offered,current.live?.answered,current.live?.lessons,current.live?.saved,current.vision?.frames,current.vision?.paired);
    await page.screenshot({path:join(output,name+".png")});
    await writeFile(join(output,"results.json"),JSON.stringify(result,null,2));
  }
  try {
    await page.goto(origin+"?"+new URLSearchParams({place:city,weather:"sim",model:"on",edge:"1",rate:"4"}));
    await waitFor(()=>window.lab?.model?.()?.state==="ready"&&lab.live()?.ready);
    await stage("startup");
    assert.equal(result.startup.site,city);
    assert.match(result.startup.mission,/survey/i);
    if(process.env.EXPECT_MOTION_ONLY)assert.equal(result.startup.motionOnly,true);
    assert.equal(result.startup.live.lessons,0);
    const toggle=page.locator("#voiceToggle"),mic=page.locator("#speak"),input=page.locator("#instruction");
    assert.equal(await mic.isVisible(),false);
    await page.click('[data-view="diagnostics"]');
    assert.equal(await toggle.getAttribute("aria-checked"),"false");
    await toggle.click();
    await page.click('[data-view="flight"]');
    await mic.click();
    await waitFor(()=>document.querySelector("#instruction").value!==""||/unclear|unavailable/i.test(document.querySelector("#notice").textContent));
    await stage("draft");
    assert.equal(result.draft.draft,"Find the purple parcel");
    assert.doesNotMatch(result.draft.mission,/purple/i);
    assert.ok(!result.draft.events.some(e=>e.event==="command"&&e.command==="purple parcel"));
    await page.click("#send");
    await waitFor(()=>JSON.parse(document.querySelector("#flightLog").textContent).some(e=>e.event==="command"&&e.command==="purple parcel"));
    await stage("sent");
    assert.equal(result.sent.draft,"");
    await waitFor(()=>JSON.parse(document.querySelector("#flightLog").textContent).some(e=>e.event==="confirmed"&&e.command==="purple parcel"),180000);
    await stage("confirmed");
    const hit=result.confirmed.events.find(e=>e.event==="confirmed"&&e.command==="purple parcel");
    assert.equal(hit.id,135);
    assert.ok(result.confirmed.events.some(e=>e.event==="scan"&&e.expected===hit.id&&e.observed===hit.id&&e.drone===hit.drone&&e.consecutive>=2));
    await page.evaluate(()=>window.dispatchEvent(new Event("rotormind:mute")));
    assert.equal(await mic.isVisible(),false);
    await input.fill("Survey");
    await page.click("#send");
    await waitFor(()=>JSON.parse(document.querySelector("#flightLog").textContent).find(e=>e.event==="command")?.command==="Survey");
    await waitFor(()=>lab.live()?.answered>0&&lab.live().saved>0&&lab.vision()?.paired>0,240000);
    await stage("delivery");
    const {flight,model,live,vision}=result.delivery;
    assert.match(flight,/Action\s+[\d.]+%/);
    assert.equal(model.state,"ready");
    assert.ok(model.experts<=7&&model.experts>0);
    assert.equal(live.failed,null);
    assert.ok(vision.frames>0&&vision.lessons>0);
    assert.equal(vision.failed,0);
    assert.ok(result.delivery.events.some(e=>e.event==="delivered"));
    assert.ok([...files].some(n=>n.startsWith("/brain/expert-")));
    for(const file of ["/brain/manifest.json","/flight.bin","/vision.bin","/audio.bin"])assert.ok(files.has(file),file);
    await page.reload();
    await waitFor(()=>window.lab?.model?.()?.state==="ready"&&lab.live()?.ready&&lab.live().lessons>0);
    await stage("restored");
    assert.ok(result.restored.live.lessons>=live.saved);
    assert.ok(result.restored.vision.paired>=vision.paired);
    assert.equal(await mic.isVisible(),false);
    assert.deepEqual(errors,[]);
    assert.deepEqual(posts,[]);
    result.pass=true;
  } finally {
    result.final=await capture().catch(()=>null);
    result.expertFiles=[...files].filter(n=>n.startsWith("/brain/expert-")).length;
    await writeFile(join(output,"results.json"),JSON.stringify(result,null,2));
    await context.close();
    await browser.close();
  }
}
run().catch(error=>{ console.error(error);process.exitCode=1; });
