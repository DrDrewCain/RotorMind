# Voice commands on the device

Voice starts **off** on every page load. The microphone appears in Flight only
after you enable **Diagnostics → Voice commands**. The switch alone never
opens the microphone. Tap the mic to capture up to five seconds of mono audio.
Tap it again to finish early. Check the draft and press **Send** to issue it.
Typed commands still work with voice off.

Turn voice off, press Escape during capture, or leave the tab to cancel. The
page releases the microphone, ignores late permission grants and queued
samples, and clears an unedited voice draft on mute. Editing the text makes
it a manual command. The browser uses a temporary buffer and local inference.
It has no audio upload or recording endpoint. Submitted instructions follow
the same path as typed instructions, including any enabled flight records.

**Anyone in earshot can supply a phrase.** Speaker authentication, voice
isolation between people and hardware flight control are outside this build.
The encoder recognizes Stop, Resume, Fly home, Survey, and requests to find
a red, blue, green, yellow, purple or orange parcel. It can mishear negation
or background speech. Review every draft.

## Using a switch without a central server

The software switch works in the tab. For a physical device, use a microphone
with a hardware cutoff or a locally switched mic circuit. The cutoff should
still work when the browser is closed or the host software is unresponsive.
A change in audio level alone cannot tell the page that a switch was moved.

A local embedding application can install `window.rotorMindMicSwitch` before
the simulator starts. Provide an `EventTarget` with a read-only boolean
`allowed` getter. Return true only for a connected device reporting an
unmuted input. Emit `change` on transitions and disconnection. The page
locks Voice commands while blocked. Reconnecting or unmuting leaves it off
until the operator opts in again. For a one-time software revoke, dispatch
`window.dispatchEvent(new Event("rotormind:mute"))`. Neither path can begin
a recording. These hooks reflect device state in the UI and provide no
hardware enforcement. A board-specific driver still needs to supply it.

On a locally hosted lab, `--no-voice` also withholds the audio weights and
sets `Permissions-Policy: microphone=()`. Omit the optional checkpoint to
get the same behavior. Reload already open tabs after changing host policy.

## Rebuild the audio input

The 320,000-parameter encoder learns a frequency mask and a temporal
representation. It projects into the same 896-dimensional space used by
the browser model. Each class is compared with a phrase encoded by the
local MoE. Low confidence and the unknown class produce no draft.
There is no continuous listener or separate speech-to-text runtime.

The data builder uses macOS system voices and FFmpeg. Use an existing local
LibriSpeech folder for optional background examples or omit `--speech`.
Keep recordings and checkpoints outside Git.

```sh
out=$(mktemp -d)
python -m scripts.command_audio "$out/commands" --speech /path/to/LibriSpeech
node scripts/command_states.mjs checkpoints/minimac-web "$out/states.json"
python -m scripts.train_audio_input "$out/commands" "$out/states.json" "$out/adapter" --epochs 50
```

Inspect `scores.json`, including false accepts. To enable the local test,
place the validated `audio.bin` under `checkpoints/minimac-13-moe-jepa/`
and restart the lab with the matching browser package. Keep an existing
checkpoint backed up. See the [model card](../../MODEL_CARD.md) for the
synthetic test conditions. The [earlier audio experiments](../../SPEECH.md)
use a different training objective.

[Documentation](../README.md)
