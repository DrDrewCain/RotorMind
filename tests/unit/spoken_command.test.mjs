import assert from "node:assert/strict";
import test from "node:test";
import {spokenCommand} from "../../scripts/spoken_command.js";

function element() {
  const node = new EventTarget();
  node.setAttribute = (name, value) => {node[name] = value;};
  node.value = "";
  node.focus = () => {};
  return node;
}

const settled = () => new Promise(resolve => setImmediate(resolve));

function setup(t, {pending = false, hardware = false, answer = async () => ({command:"Fly home"})} = {}) {
  const track = Object.assign(new EventTarget(), {
    readyState: "live", muted: false, stop() {this.readyState = "ended";},
  });
  const stream = {getTracks: () => [track], getAudioTracks: () => [track]};
  const permission = Promise.withResolvers();
  const requested = Promise.withResolvers();
  const bridge = Object.assign(new EventTarget(), {allowed: false});
  const listening = [];
  let requests = 0, encodes = 0, port;
  class AudioContext {
    sampleRate = 16000;
    audioWorklet = {addModule: async () => {}};
    async close() {}
    async resume() {}
    createMediaStreamSource() {return {connect() {}};}
  }
  class AudioWorkletNode {
    constructor() {this.port = port = {};}
  }
  const mediaDevices = {getUserMedia() {
    requests++;
    requested.resolve();
    return pending ? permission.promise : Promise.resolve(stream);
  }};
  const window = Object.assign(new EventTarget(), {AudioWorkletNode, setTimeout});
  if (hardware) window.toroMindMicSwitch = bridge;
  const mocks = {AudioContext, AudioWorkletNode, navigator: {mediaDevices}, window, document: new EventTarget()};
  for (const [key, value] of Object.entries(mocks)) {
    const original = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {configurable: true, value});
    t.after(() => {
      if (original) Object.defineProperty(globalThis, key, original);
      else delete globalThis[key];
    });
  }
  const [mic, field, notice, toggle] = Array.from({length:4}, element);
  const core = {status: () => ({state:"ready"})};
  spokenCommand(core, "test", mic, field, notice, toggle, async () => () => {
    encodes++;
    return answer();
  }, on => listening.push(on));
  return {listening, mic, field, notice, toggle, track, window,
    requested: requested.promise, grant: () => permission.resolve(stream),
    counts: () => [requests, encodes],
    allow(value) {bridge.allowed = value; bridge.dispatchEvent(new Event("change"));},
    fill() {port.onmessage({data:new Float32Array(80000)});},
  };
}

test("voice starts off and a hardware interlock only grants permission to opt in", async t => {
  const s = setup(t, {hardware:true});
  assert.ok(s.mic.hidden && s.toggle.disabled);
  s.toggle.onclick();
  await s.mic.onclick();
  assert.deepEqual(s.counts(), [0,0]);
  s.allow(true);
  assert.equal(s.toggle["aria-checked"], "false");
  s.toggle.onclick();
  assert.deepEqual(s.counts(), [0,0]);
  await s.mic.onclick();
  s.allow(false);
  s.fill();
  assert.equal(s.track.readyState,"ended");
  assert.deepEqual(s.counts(), [1,0]);
  assert.equal(s.field.value,"");
  s.allow(true);
  assert.ok(s.mic.hidden);
});

test("late permission cannot start listening after cancellation, even if re-enabled", async t => {
  const s = setup(t, {pending:true});
  s.toggle.onclick();
  const attempt = s.mic.onclick();
  await s.requested;
  s.toggle.onclick();
  s.toggle.onclick();
  s.grant();
  await attempt;
  assert.equal(s.track.readyState,"ended");
  assert.deepEqual(s.counts(), [1,0]);
  assert.equal(s.mic["aria-pressed"],"false");
});

for (const event of ["mute","ended","Escape","pagehide","toromind:mute","visibilitychange"]) {
  test(event+" cancels audio and discards queued samples", async t => {
    const s = setup(t);
    s.toggle.onclick();
    await s.mic.onclick();
    if (event==="Escape") s.window.dispatchEvent(Object.assign(new Event("keydown"), {key:"Escape"}));
    else if (event==="visibilitychange") {
      document.hidden = true;
      document.dispatchEvent(new Event(event));
    } else (["mute","ended"].includes(event)?s.track:s.window).dispatchEvent(new Event(event));
    s.fill();
    assert.equal(s.track.readyState,"ended");
    assert.equal(s.toggle["aria-checked"],"false");
    assert.deepEqual(s.counts(), [1,0]);
  });
}

test("recognition drafts a command for confirmation and mute withdraws it", async t => {
  const s = setup(t);
  s.toggle.onclick();
  await s.mic.onclick();
  s.fill();
  assert.match(s.notice.textContent,/Working out/);
  await settled();
  assert.equal(s.field.value,"Fly home");
  assert.match(s.notice.textContent,/press Send/);
  assert.equal(s.track.readyState,"ended");
  s.window.dispatchEvent(new Event("toromind:mute"));
  assert.equal(s.field.value,"");
});

for (const [name, act] of [
  ["Escape", s => s.window.dispatchEvent(Object.assign(new Event("keydown"), {key:"Escape"}))],
  ["muting", s => s.window.dispatchEvent(new Event("toromind:mute"))],
  ["typing", s => {s.field.value = "Survey"; s.field.dispatchEvent(new Event("input"));}],
]) {
  test(name+" while the model is still working out a command drops its answer", async t => {
    const answer = Promise.withResolvers();
    const s = setup(t, {answer: () => answer.promise});
    s.toggle.onclick();
    await s.mic.onclick();
    s.fill();
    act(s);
    answer.resolve({command:"Fly home"});
    await settled();
    assert.notEqual(s.field.value,"Fly home");
    assert.doesNotMatch(s.notice.textContent,/press Send/);
  });
}

test("a model that fails to answer turns voice off and says so", async t => {
  const s = setup(t, {answer: async () => {throw Error("no answer");}});
  s.toggle.onclick();
  await s.mic.onclick();
  s.fill();
  await settled();
  assert.equal(s.toggle["aria-checked"],"false");
  assert.match(s.notice.textContent,/Voice unavailable/);
});

test("typed instructions survive a voice shutdown", async t => {
  const s = setup(t);
  s.toggle.onclick();
  await s.mic.onclick();
  s.field.value = "Survey";
  s.field.dispatchEvent(new Event("input"));
  s.toggle.onclick();
  s.fill();
  assert.equal(s.field.value,"Survey");
  assert.deepEqual(s.counts(),[1,0]);
});

test("the page is told to stay silent before the microphone opens and is released on every way out", async t => {
  const asked = setup(t, {pending:true});
  asked.toggle.onclick();
  const attempt = asked.mic.onclick();
  await asked.requested;
  assert.deepEqual(asked.listening, [true]);
  asked.toggle.onclick();
  assert.deepEqual(asked.listening, [true, false]);
  asked.grant();
  await attempt;
  assert.equal(asked.listening.at(-1), false);
  const heard = setup(t);
  heard.toggle.onclick();
  await heard.mic.onclick();
  assert.equal(heard.listening.at(-1), true);
  heard.fill();
  assert.equal(heard.listening.at(-1), false);
});
