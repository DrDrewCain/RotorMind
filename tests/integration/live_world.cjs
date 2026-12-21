// Run with node --test tests/integration/live_world.cjs. All requests are intercepted.
const {test} = require("node:test");
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {join} = require("node:path");

function snapshot(mode, started) {
  const now = Date.now()/1000;
  const step = mode === "restarted" ? 12 : 7692;
  if (mode === "checkpoint" || mode === "validating") {
    const reported=snapshot("live",started);
    reported.at-=19;
    reported.step=7699;
    reported.checked=7680;
    reported.checks=[7660,7680].map(step=>({...reported.checks[0],step}));
    if(mode==="validating"){
      reported.phase="Validating";
      reported.pendingStep=7700;
    }
    return reported;
  }
  if(mode==="replay"){
    const reported=snapshot("live",started);
    reported.goal=.9;
    reported.gate={ready:false,passed:17,blocked:["recorded"],required:18};
    reported.motion.recorded={score:[249,448],base:[249,448],window:[60,120],
      originalWindow:[60,120],history:[],cumulative:[],helped:0,hurt:0,updates:448,delta:0};
    return reported;
  }
  const counts = {action:[91,100], recall_crate:[94,100], recorded:[95,100], simulation:[96,100]};
  return {
    started, step, checked:step, digest:"a".repeat(64),
    phase:"Learning", at:now-(mode === "stale" ? 80 : 0),
    motionAt:now-(mode === "oldMotion" ? 80 : 0),
    gate:{ready:true,passed:18,blocked:[],required:18},
    domains:["action"], guards:["recall_crate"], history:[],
    motion:{}, window:counts, baseline:counts, control:counts, validation:counts,
    checks:[{step, score:counts, digest:"a".repeat(64)}],
    totals:counts, size:1, updates:{}, deltas:{}, excluded:0, excludedValidation:0
  };
}

test("redrawing offline scores cannot restore eligibility", async t => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport:{width:390,height:920}});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  const now = Date.now()/1000;
  let mode = "live";
  await page.route("**/*", route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/") return route.fulfill({path:join(__dirname,"../../scripts/live_world.html")});
    if (path !== "/state.json" || mode === "down") return route.abort();
    const age = {stale:600,checkpoint:300,validating:300,oldMotion:120,restarted:60,replay:30}[mode] ?? 3600;
    return route.fulfill({json:snapshot(mode,now-age)});
  });
  const waitFor = (selector, value) => page.waitForFunction(
    ([id,text]) => document.querySelector(id).textContent === text,
    [selector,value], {timeout:5000}
  );
  await page.goto("http://127.0.0.1/");
  await waitFor("#ready","Eligible");
  const first = await page.innerText("#runStarted");
  assert.equal(await page.innerText("#adapterLabel"),"Live adapter");
  assert.match(await page.innerText("#lastUpdate"),/ago|now/);
  mode = "down";
  await waitFor("#status","Disconnected");
  assert.equal(await page.locator("#ring").isVisible(),false);
  assert.equal(await page.locator("#digest").isVisible(),false);
  assert.equal(await page.locator("#retry").isVisible(),true);
  assert.equal(await page.innerText("#adapterLabel"),"Saved adapter");
  await page.click("#toggle");
  assert.equal(await page.innerText("#ready"),"On hold");
  assert.equal(await page.innerText("#status"),"Disconnected");
  mode = "stale";
  await waitFor("#status","Stale feed");
  assert.equal(await page.innerText("#adapterLabel"),"Saved adapter");
  assert.match(await page.innerText("#lastUpdate"),/8[0-9]s ago/);
  assert.equal(await page.innerText("#ready"),"On hold");
  mode = "checkpoint";
  await page.click("#retry");
  await waitFor("#status","Waiting for checkpoint");
  assert.equal(await page.innerText("#ready"),"On hold");
  assert.equal(await page.locator("#ring").isVisible(),false);
  mode = "validating";
  await waitFor("#status","Validating step 7,700");
  assert.equal(await page.innerText("#ready"),"On hold");
  mode = "oldMotion";
  await waitFor("#status","Live training");
  assert.equal(await page.innerText("#ready"),"On hold");
  assert.equal(await page.locator("#ring").isVisible(),true);
  mode = "restarted";
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow",{persisted:true})));
  await waitFor("#step","12");
  assert.notEqual(await page.innerText("#runStarted"),first);
  assert.match(await page.innerText("#transition"),/New run.*7,692/);
  assert.equal(await page.locator("#retry").isVisible(),false);
  assert.equal(await page.locator("#digest").isVisible(),true);
  assert.equal(await page.innerText("#adapterLabel"),"Live adapter");
  assert.equal(await page.innerText("#ready"),"Eligible");
  mode = "replay";
  await waitFor("#headline","1 check remaining");
  assert.match(await page.innerText("#replayNote"),/Replay complete.*249 \/ 448.*404/);
  await page.click("#replayNote");
  assert.match(await page.innerText("#description"),/155 more correct/);
  assert.match(await page.innerText("#description"),/Training steps/);
  assert.deepEqual(errors,[]);
});

test("a resumed tab cannot replace a newer run with archived scores", async t => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage();
  const started = Date.now()/1000 - 60;
  let report = snapshot("restarted",started);
  await page.route("**/*", route => {
    const path = new URL(route.request().url()).pathname;
    if(path==="/")return route.fulfill({path:join(__dirname,"../../scripts/live_world.html")});
    if(path==="/state.json")return route.fulfill({json:report});
    return route.abort();
  });
  await page.goto("http://127.0.0.1/");
  await page.waitForSelector("#stamp:visible");
  for(const earlier of [snapshot("live",started-3600),{...report,step:11}, {...report,checked:11}]) {
    report = earlier;
    const polled = page.waitForResponse("**/state.json");
    await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow",{persisted:true})));
    await polled;
    await page.waitForFunction(()=>document.getElementById("status").textContent==="Outdated response",null,{timeout:2500});
    assert.equal(await page.innerText("#ready"),"On hold");
    assert.equal(await page.locator("#stamp").isVisible(),false);
    assert.equal(await page.locator("#ring").isVisible(),false);
    assert.equal(await page.locator("#step").textContent(),"12");
    report = snapshot("restarted",started);
    await page.click("#retry");
    await page.waitForSelector("#stamp:visible");
    assert.equal(await page.innerText("#status"),"Live training");
  }
});

test("preparing the next run invalidates the old gate even before step zero", async t => {
  const browser = await chromium.launch({channel:"chrome",headless:true});
  t.after(() => browser.close());
  const page = await browser.newPage();
  const started = Date.now()/1000 - 60;
  const old = snapshot("live",started - 3600);
  old.digest = "72494bcd9854ed".padEnd(64,"0");
  old.gate = {ready:false,passed:14,required:18,blocked:["action"]};
  let report = old;
  await page.route("**/*", route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/") return route.fulfill({path:join(__dirname,"../../scripts/live_world.html")});
    if (path === "/state.json") return route.fulfill({json:report});
    return route.abort();
  });
  const wake = async next => {
    report = next;
    const polled = page.waitForResponse("**/state.json");
    await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent("pageshow",{persisted:true})));
    await polled;
    await page.waitForFunction(() => pending === null);
  };
  await page.goto("http://127.0.0.1/");
  await page.waitForSelector("#stamp:visible");
  assert.equal(await page.innerText("#step"),"7,692");
  await wake({started,phase:"Preparing inputs"});
  assert.equal(await page.isVisible("#board"),false);
  await wake(old);
  assert.equal(await page.isVisible("#ring"),false);
  assert.equal(await page.isVisible("#stamp"),false);
  const next = snapshot("replay",started);
  next.step=12;
  next.checked=12;
  next.checks[0].step=12;
  await wake(next);
  assert.equal(await page.innerText("#step"),"12");
  assert.equal(await page.innerText("#headline"),"1 check remaining");
  assert.match(await page.innerText("#transition"),/New run.*7,692/);
  assert.equal(await page.innerText("#digest"),next.digest.slice(0,14));
});
