# A long life from zero (plan fixed 2026-12-17, before any run)

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

**Why again.** The crossing study ended twice on a check of the step after the encoder, so the last version was never measured. The earlier versions were, and came out level with their untrained copy or behind it. They also lacked what the published successes have:

| | Published | Here so far |
|---|---|---|
| Experience | LeWorldModel (arXiv 2603.19312): about 0.9 to 3.9 million frames per environment, 10 epochs, recorded beforehand | 14,400 frames in one hour, each used about 8 times |
| Own action | EB-JEPA (arXiv 2602.03604): 97% success, 1% without the loss that recovers the action from two latents | no such loss |
| SIGReg | LeWorldModel: prediction + 0.1 × SIGReg, no stop-gradient, 128 × 4 latents | 0.5 × prediction + 0.5 × SIGReg, 32 latents |

None of these papers starts from zero on one live stream. That part is our question, not a known result. Their inputs are pictures and their measure is planning, so nothing here is promised by them.

**Requirement, set by the owner:** it starts from nothing, learns from what it watches, and beats simple rules and an untrained copy.

## The run
- **One life** is 30 recorded hours of one city, one after the other: 432,000 frames. Weights, optimiser, scaling and replay go on from hour to hour. The 32 s window starts afresh with each hour, because each recorded hour builds its world anew.
- **Question, labels and the t + 8 rule** stay: does the crossing ahead open within 5 s.
- **Readout:** the page's running ridge, unchanged and the same for every learner. No gate in front of the encoder any more; the count through the same ridge is reported beside it (0.055 on `data/live-02`, table 0.044).

## Three versions, no more
All: encoder of 32 s, width 256, latent 128, scaled latents, predictor with the pace as action.
- **A:** as before. Only the hours are new.
- **B:** the published form: latent prediction + 0.1 × SIGReg on at least 512 latents, no stop-gradient, plus recovering the pace from two latents. No decoder.
- **C:** B with the decoder of the present, which helped here in tuning.

One learning rate each, named before the run. The loss that recovers the pace has weight 1, which is our choice.

## Beside them, on the same hours
The untrained copy of each; this second's numbers; 32 s given directly, through the ridge and through the small network; a running PCA of the 32 s to 128 numbers; the plain rate; the table by signal and seconds closed.

## Order
1. **Choosing:** 9 of the 19 kept cities. After 10 hours the best version by hours 5 to 10 goes on to 30 hours; the others stop and are reported.
2. **Confirming:** the other 10, that one version, once. Episode 3 is not scored, since earlier tuning saw it.
3. **The end:** Mumbai, Paris, São Paulo and Tokyo, once, and only if the marks are met in step 2.

## Marks, for hours 20 to 30, intervals over cities
- **It learned by watching:** better than its untrained copy, this second's numbers and the plain rate, all three intervals above zero.
- **Worth using:** also no more than 0.01 behind the best simple learner, the table included.
- **Reported whatever comes:** the curve by hour for every learner, the health of the latents, every stopped version.

If the first mark is missed while the curve still falls in the last ten hours, the finding is "not enough experience yet" and says how steep it is. If the curve is flat, the cause is elsewhere and the next step is the kind of input, a camera picture, where the published results are.

## Built and named before any scored run (2026-12-17)
The code is `src/world/long_life.py` and `scripts/live_long.py`, with tests in `tests/unit/test_long_life.py` and `tests/unit/test_live_long.py`. Only a one-hour timing has run; nothing is scored. The marked points wait for an answer before any long run.
- **Cities.** Of the 19 kept streams in alphabetical order, every other one from the second chooses: Bangkok, Berlin, Hong Kong, Los Angeles, New York, San Diego, San Jose, Shanghai and Vancouver. The other ten confirm: Amsterdam, Barcelona, Chicago downtown, Las Vegas, Miami, Rome, San Francisco, Seattle, Toronto and Washington.
- **Hours.** Episodes 1 to 30, in order. Episode 3 is watched like the others and left out of every score.
- **Replay.**
  - Each city keeps the last 6 hours whole. Of every older hour it keeps 5 pieces of 120 s, starting at 0, 720, …, 2,880 s.
  - Frames are kept in half precision. The largest rounding is 0.5 on a distance of up to 1,671 m, and no column passes 2,048. The two columns of the own change are kept in single precision.
  - Each learning step draws its moments evenly from every moment and machine whose 40 s window lies inside one kept piece. From the current hour it takes only moments with t + 8 no later than now.
  - At hour 30 this is 36,000 s, or 29.1 MB a city with the pace and own columns counted: 262 MB for the 9 cities and 291 MB for the 10.
  - At each hour's border the old and the new pool exist together for a moment.
- **Rates.** 1e-4 for A, B and C.
- **Marked: B's 512 latents.** B draws 86 moments, so the present and the five goal latents give 516 latents for SIGReg. They come from overlapping windows of 86 moments.
- **Marked: the own change, in place of the pace.**
  - The pace is column 5 of the frame, so recovering it would only decode the present.
  - B and C instead recover the change of speed and charge from t to t + 1, from the latents at t and t + 1. Each change is scaled by its running mean and spread, and the loss has weight 1.
  - The speed change is itself the next frame's `accel` column.
- **Decoders.** A keeps its decoder as before: weight 0.5, reading the predicted latents 1, 2, 3, 5 and 8 s ahead and the present one. C's decoder reads only the present latent, with weight 0.5.
- **The border.** No window and no target crosses it. A lesson whose t + 8 falls after the hour's end is dropped, which is at most the last 8 s of each hour.
- **Untrained copy.** The same seeds give A, B and C the same untrained encoder, so one untrained copy serves all three.
- **Scaled latents** are not used, because the ridge scales each window itself.
- **Marked: the readout.** This is the timing hour on the 9 cities, minutes 30 to 60. It is one hour and not a result.
  - On the watched versions' 128 latents, the ridge picked its weakest strength in every window of every city, checked at the hour's end. 37 to 40% of its forecasts end at 0 or 1, and it scores 0.333 to 0.349, against 0.219 for a running plain rate.
  - Through the untrained copy, 12% end at 0 or 1 and it scores 0.250.

## Decided on the marked points (2026-12-17, before any scored run)
Where this differs from the text above, this counts.

- **The readout.** The page's ridge is built for separate deliveries. Here its lessons are seconds of the same wait, so leaving one out leaves its near copy in, and the weakest strength always wins. It would have decided the marks, not the encoder. Two repairs are compared on raw inputs only, with no encoder in sight, over hours 1 to 5 of the choosing cities:
  - **Waits left out:** the same ridge, with strengths chosen by leaving out whole waits.
  - **Refit from its own past:** every 10 minutes, up to 3,000 asked moments are drawn evenly from the replay pool and put through the encoder as it is now; one ridge is fitted on them, its strength chosen over five groups of whole waits, and used for the next 10 minutes. Nothing is stale, there is no rate, and the past hours count. Before the first fit the forecast is the plain rate.
  - The one with the lower mean Brier over this second's numbers and 32 s given directly is used for every learner. If with neither of them this second's numbers reach the plain rate, the runs wait.
  - The small network, trained from the same pool, is reported beside it for every learner.
- **Own action: left out.** The pace is an input here and hardly changes the next second, so recovering it, or the change it causes, teaches nothing. The published gain came from pictures in which the action cannot be seen. So B is LeWorldModel's form, which has no such loss either, and C is B with the decoder of the present.
- **SIGReg in B and C** reads 512 separate present moments, drawn apart from the batch of 32. So B differs from A in its loss only.
- **Simple learners** for "worth using": this second's numbers, 32 s given directly, the running PCA, each through both readouts, the plain rate and the table. The mark is met when the mean is no more than 0.01 behind the best of them.
- **Running PCA:** 128 directions of the scaled 32 s, recomputed at each refit from the same 3,000 moments.
- **"Still falls":** the slope over hours 21 to 30 of the candidate's Brier less the plain rate's, with its interval over cities below zero.
- **Scored seconds:** every asked moment of hours 21 to 30; for choosing, of hours 6 to 10.
- **Health** is measured on 512 separate present moments for every version.
- **All versions start again at hour 1.** The timing hour is not continued.


## How the decisions are read (2026-12-17, before the readout comparison runs)
1. **Marks and readouts.** In "it learned by watching", the candidate and its opponents (the untrained copy, this second's numbers and the plain rate) are all scored through the chosen ridge. The small network is reported only. In "worth using", each simple learner counts through both readouts, and the best of them sets the bar.
2. **A wait** is an unbroken run of asked seconds of one machine, the unit `waits_in` counts. Asked moments are those `scored_of` uses: valid, moving stage, label present, second 31 or later.
3. **The refit's draw.** It takes up to 3,000 asked moments at random, without replacement, from the moments in the pool whose label has joined, that is, with t + 8 no later than now.
4. **The five groups.**
   - The waits are split in time order into five groups of about equal size, not at random.
   - The reason: two machines waiting at one crossing at one moment share their label. A random split would let one predict the other and push the choice back towards the weakest strength.
5. **Strengths.**
   - Both repairs choose from four: 0.01, 1, 100 and 10,000 times the number of varying inputs.
   - The constant is not penalised. So a readout with nothing to go on can fall back to the plain rate instead of being forced to be bold.
   - How often each strength is picked is reported. If the strongest wins in most fits for an input, a straight line can read nothing from that input, and that is a finding.
6. **Scoring the readout comparison.**
   - The scored moments are the asked moments of hours 1, 2, 4 and 5, from second 31 on; episode 3 is left out.
   - The Brier score is averaged within each city, then over the 9 cities.
   - Until a readout has its first fit, its forecast is the plain rate.
   - "Reaching the plain rate" means a mean no higher than the plain rate's on the same moments.
7. **The life's plain rate** is the mean of every label that has joined so far, carried across hours. It is 0.5 before the first label. The table also carries across hours.
8. **The small network.**
   - It has 64 hidden units, a sigmoid output and squared error.
   - Each second it takes 32 labelled moments from the pool, through the encoder as it is now, and makes one Adam step at 3e-4. The rate is the same for every input.
9. **Choosing, the curve and health.**
   - "Best by hours 6 to 10" means the lowest mean Brier over the 9 cities, through the chosen readout.
   - The curve is "flat" when the interval of the slope over hours 21 to 30 contains zero.
   - Health is measured every 300 s on 512 moments: the spread of the latents and their effective rank, at most 128.

## The readout comparison (2026-12-17, raw inputs, before any scored run)

The comparison used raw inputs only: hours 1, 2, 4 and 5 of the 9 choosing cities, scored from second 31. The Brier score was averaged within each city, then over the cities. Both repairs choose among the four strengths, with the constant not penalised. Results are in `data/live-03/readout-choice`, made by `python -m scripts.readout_choice`.

| | this second's numbers | 32 s given directly | mean of the two |
|---|---|---|---|
| plain rate | 0.2199 | 0.2199 | |
| waits left out | 0.2568 | 0.2314 | 0.2441 |
| refit from the pool | 0.1991 | 0.1071 | 0.1531 |

**The rule chooses the refit from the pool, for every learner.** This second's numbers through it come in under the plain rate in all 9 cities, so the runs may go ahead.

How often each strength was picked (0.01, 1, 100 and 10,000 times the number of varying inputs):

| | 0.01 | 1 | 100 | 10,000 |
|---|---|---|---|---|
| refit, this second | 0 | 144 | 110 | 6 |
| refit, 32 s | 34 | 220 | 4 | 2 |
| waits bank, this second | 9,482 | 39,139 | 49,893 | 70,634 |
| waits bank, 32 s | 68,574 | 53,415 | 11,654 | 35,505 |

Fits whose labels never varied are counted apart: 967 in the bank and 1 in the refit. In the refit, the strongest strength almost never wins, so a line finds something in both inputs.

**Why waits left out lost.** Its groups hold the waits of one machine, but machines wait together:
- 59% of waits overlap in time with a wait on another machine.
- 44% of asked moments have another machine asked in the same second.
- Such pairs agree on the label 64.3% of the time, against 58.6% by chance.

So a left-out wait is still predicted from its twin on another machine. The 32 s bank then picks the weakest strength in 41% of its fits, and that is the same failure the page's ridge had. The bank's other weakness is its window: at most 300 lessons, and only 30 or 100 in two of its three fits.

**The page's ridge would have failed here as well.** The waits bank is the page's ridge with two repairs: whole waits left out, and a fourth, stronger strength. Even with both, it ends above the plain rate on both inputs. Without them, as marked above for the timing hour, the page's ridge picked its weakest strength in every window of every city on the watched latents, and it scored 0.333 to 0.349 against 0.219 for the plain rate. It was not run on these raw-input moments; the repaired bank stands in for it as its better case.

**The bar this sets, on the same moments (hours 1, 2, 4 and 5, from second 31):**

| | Brier |
|---|---|
| plain rate | 0.2199 |
| this second's numbers, refitted ridge | 0.1991 |
| 32 s given directly, refitted ridge | 0.1071 |
| table by signal and seconds closed | 0.0402 |

The table is lowest in every city, from 0.019 (San Diego) to 0.074 (Shanghai). It uses no future: seconds closed counts up from the past, and the signal is the present reading. Its keys are not hidden from the learners. The frames carry crossing_m, crossing_signal and crossing_open (only crossing_change is withheld), so 32 s of frames hold seconds closed up to 32. A linear readout cannot count them; the table can.

So "worth using" will ask the latent learner to come within 0.01 of the table, the strongest simple learner. On hours 1 to 5 that means a mean of no more than about 0.050, where the 32 s inputs through a line reach 0.107. Made by `python scripts/readout_choice.py --simple`, in `data/live-03/readout-choice/simple.json`. The plain rate there is the comparison's to the last digit, so both are scored on the same moments.

## Read while building the runs (2026-12-17)

- **Labels enter the replay pool when they join**, at t + 8, and not before. Refits and networks draw only labelled moments, so they cannot see a label early.
- **The five groups of a refit never split waits that overlap in time**, on any machine. Overlapping waits form one block, and the blocks are cut in time order into five groups of about equal size.
- **The fixed health sample** is 512 present moments per start. They are drawn once, without repeats, from seconds 31 to 299 of hour 1, so every reading looks only at seconds already seen. Health is read every 300 s for every version, the untrained copy included.
- **The untrained copy's life carries every simple learner:**
  - this second's numbers, 32 s given directly, and the running PCA, each through the refitted ridge and the network;
  - the plain rate and the table.

  None of these depends on the encoder, so they run once instead of once per version.
- **The untrained copy draws exactly what the watched versions draw.** Its refits and network batches take the same moments, with the same seeds, as A, B and C, so any difference comes from the encoder alone. The draws depend only on the start's seed, the moment and the labels in the pool.
- **Inputs.**
  - Raw inputs are scaled by the running frame statistics before the ridge, the PCA and the network.
  - The running PCA is computed by a randomised method: 160 columns and four power rounds. It is recomputed at each refit from the same drawn moments.
  - Until it exists, the PCA learner stands in with the plain rate. Until a ridge has its first fit, it does the same.
- **The network** has 64 hidden units, a sigmoid and squared error. It is trained on 32 labelled pool moments a second, one Adam step at 3e-4 for every learner. The latent learner's inputs pass through the encoder as it is at that second.
- **The own-change loss is gone from the code**, together with its weights and statistics.
- **Asked moments** have a valid label, a moving stage and a second of 31 or later. The life and the scores use this same mask.
