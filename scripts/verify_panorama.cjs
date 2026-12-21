// Run against a local world_lab with both checkpoints. A fresh browser
// context gives this test its own IndexedDB and leaves the pilot's history alone.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const origin = "http://127.0.0.1:" + (process.env.PORT || "7476") + "/";
const state = page => page.evaluate(() => ({
  model: window.lab?.model?.(), live: window.lab?.live?.(), vision: window.lab?.vision?.()
}));

async function check(){
  const browser = await chromium.launch({channel:"chrome",headless:true,
    args:["--enable-unsafe-swiftshader","--disable-background-networking","--mute-audio"]});
  const viewport = {width:1280,height:800};
  const context = await browser.newContext({viewport,
    ...(process.env.RECORD ? {recordVideo:{dir:process.env.RECORD,size:viewport}} : {})});
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await context.route("**/*", route => route.request().url().startsWith(origin) ? route.continue() : route.abort());
  try {
    await page.goto(origin+"?place=Chicago&siteSeed=11&look=1&rate=4&model=on&weather=off");
    await page.waitForFunction(() => window.lab?.vision?.() != null, null, {timeout:60000});
    await page.click('button[data-view="diagnostics"]');
    await page.waitForFunction(() => window.lab.vision().frames>0, null, {timeout:120000});
    console.log(JSON.stringify(await state(page)));
    await page.waitForFunction(count => window.lab.vision().paired>=count, Number(process.env.PAIRS||1), {timeout:280000});
    await page.waitForFunction(() => document.querySelector("#visionStats")?.textContent.includes("ETA error"));
    const result = await state(page);
    assert.equal(result.model.state,"ready");
    assert.equal(result.model.experts,101);
    assert.ok(result.live.answered>0 && result.vision.lessons>=2);
    assert.equal(result.vision.failed,0);
    assert.ok(Number.isFinite(result.vision.vision) && Number.isFinite(result.vision.baseline));
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify(result));
    if(process.env.SHOT)await page.screenshot({path:process.env.SHOT});
    if(process.env.REPORT)require("node:fs").writeFileSync(process.env.REPORT,JSON.stringify(result,null,2)+"\n");
  } catch(error) {
    console.error(errors,await state(page));
    throw error;
  } finally {
    await context.close();
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
