# SuperMimic on RoTO Baoding: progress, problems and fixes (P1.5, LAT-51 / LAT-52)

**Status:** 2026-12-16. Shadow Hand Baoding only, one seed per configuration. The detailed log, with every number,
is in `docs/decisions.md` (2026-12-10 onwards).

## 1. Summary

We run SuperMimic's full loop on RoTO's Shadow Hand Baoding. The loop alternates three steps: collect simulator data
with the current policy, fit a world model to it, and improve the policy by backpropagating through 32 imagined steps.
The first runs learned to rotate the balls, but dropped them after about 80 steps. The world model did not see the drops coming,
and the policy learned to exploit that.

We traced this to four problems and tested a fix for each. Each test was a 20M-step run (about one hour on one L4).

| Problem | Fix | Effect |
|---|---|---|
| Drops were almost absent from the model's training data | Training windows may run into a drop; the true final state is stored | Model sees more drops coming; policy improves a little |
| The value critic learned from imagined rollouts, so it inherited the model's blindness | Fit the critic to real transitions | Critic accurate, but policy did not improve: it is queried on imagined states |
| The model lagged behind the moving policy | Half of each model batch from the newest steps | Steps to first drop 63 -> 209, return 10.8 -> 26.8 |
| The policy still exploits the model through fake rotations | Stop imagined rollouts where the model leaves reality (adaptive), or after 8 steps (fixed) | **Adaptive: first drop 285, return 38.4, 1.1 rotations. Fixed 8: first drop 221, return 36.8, 1.4 rotations** |

The best policy so far (adaptive window) reaches a return of 38.4 against about 81 for PPO at a similar number of steps. Unlike PPO,
it rotates the balls (1.1 rotations per episode, against 0.00-0.02), and 41% of its episodes have no drop at all. It is not yet
competitive on return, but the failure is now understood and each fix moved it in the right direction.

## 2. Setup

- **Task:** RoTO Shadow Hand Baoding, 600-step episodes at 60 Hz. Reward: a small dense term plus 10 per goal switch.
  An episode ends when the balls are 15 cm apart or one falls. **There is no drop penalty**: a drop only ends the episode.
- **Loop:** 4096 envs on one Modal L4. World model: SuperMimic's deterministic 3 x 2048 MLP, trained on 33-frame windows.
  Policy: BPTT through 32 imagined steps, critic for the remainder, gamma 0.99. Replay ratio 64, one policy batch per round,
  buffer of the last 1000 steps per env. Reward and termination are exact rules applied to the predicted state, not learned.
- **Evaluation:** RoTO's protocol (deterministic actions, 512 envs x 3 windows of 599 steps, return up to the first drop).
  We also compare, from the same states, the next 32 real steps with the model's imagination.
- **Caveat on the comparison:** our policies see the full simulator state; RoTO's PPO sees proprioception and touch.

## 3. Results across runs

All runs 20M steps, seed 0, replay ratio 64 (fix_r64_p1 stopped at 8.2M).

| Run | Changes (cumulative) | Steps to first drop | Return | Rotations | Real drops the model foresees |
|---|---|---|---|---|---|
| short_r64_p1 | SuperMimic as ported | 83 | 14.7 | 0.69 | 27% |
| fix_r64_p1 | + windows may run into drops | 120 | 16.7 | 0.17 | 46% |
| real_r64_p1 | + critic fitted to real data | 63 | 10.8 | 0.53 | 39% |
| recent_r64_p1 | + half of each model batch from the newest steps | 209 | 26.8 | 0.21 | 70% |
| adaptive_r64_p1 | + adaptive imagination window | **285** | **38.4** | 1.11 | 77% |
| fixed8_r64_p1 | + fixed 8-step window (instead of adaptive) | 221 | 36.8 | **1.38** | **83%** |
| PPO (RoTO, ~19M steps) | | – | ~81 | 0.00-0.02 | – |

"Foresees": real actions replayed through the model from the start of each 32-step window.

## 4. Problems and fixes

### 4.1 Drops were missing from the model's training data

**Symptom.** Over the next 32 steps the policy dropped the balls 35-53% of the time in reality, but only 1-6% in
imagination. It also imagined 7-50x more goal switches than it achieved.

**Cause.** SuperMimic samples only training windows without an episode end inside. With 33-frame windows, every life shorter than
33 steps was never used: 23-68% of lives, depending on the run. The steps just before a drop were rarely sampled, and the final
state was never stored, because the simulator resets inside `step()`.

**Fix.** Windows may run into a drop. The true final state is recorded before the reset and used as the target; steps
after it are masked from the loss (`ReplayBuffer.sample_masked`).

**Effect.** The share of real drops the model foresees with the real actions replayed rose from 13-27% to 36-46%, and the first drop
came later. Better, but most drops stayed invisible.

### 4.2 The model misses the start of a drop

**Diagnosis** (`scripts/p1_5_divergence.py`). 93-98% of drops are the balls flying apart, not falling. The balls touch until
about 12 steps before the drop, then separate. Replaying the real actions, the model sees a drop coming 1 / 2 / 4 / 8 / 16 steps ahead in
91 / 73 / 32 / 9 / 3% of cases. 93-99% of imagined goal switches have no real counterpart, and most come after the imagined rollout
has left reality.

Whether a rollout has left reality is predictable from the imagined state itself: a small classifier reaches AUC 0.98-0.99.
This was the origin of the adaptive-window idea (section 4.5).

### 4.3 Why the reward does not stop the policy from dropping the balls

The world model learns no reward and no termination; both are exact rules applied to the *predicted* balls. If the predicted balls
stay together, no drop is scored, and no gradient points away from it. RoTO has no drop penalty either, so a drop costs only the reward
that would have followed, about 12 points. That loss reaches the policy only through the critic at the end of the imagined window.

**The critic was the second problem.** SuperMimic fits it to imagined rollouts, so it inherits the model's blindness. On real states
it predicted a return of 37 where the real one was 8, and 41 where it was 2 just before a drop.

**Fix.** Fit the critic to real transitions from the newest 256 steps, with TD(lambda) and nothing counted after a drop
(`src/dodo_contact_wm/roto/real_critic.py`).

**Effect.** The critic became accurate on real states (6.3 against a real return of 5.7), but the policy did not improve. The reason:
the policy asks the critic about the *imagined* end state. In 37% of 32-step windows the real balls had already dropped while the
model still showed them together. There the critic gave 8.5, where the truth is 0. The return the policy trained on was 16.0,
against 5.7 in reality.

### 4.4 The model is accurate enough in principle, but lags behind the policy

**Question.** Is the blindness a limit of the model (contact too sensitive to predict), or of how it is trained?

**Test** (`scripts/p1_5_frozen_model.py`). We froze the policy and kept training the same model on that policy's rollouts only,
then tested it on rollouts from a different seed. After 100 updates, the share of drops foreseen 32 steps ahead rose from 2% to 65%, and the ball
error after 32 steps fell from 27 to 4 mm. The return the policy trained on fell from 16.0 to 6.2 (real: 5.7). The same network
can see most drops; contact sensitivity can explain at most the remaining third.

The improvement is local to that policy: on rollouts of other runs' policies, the retrained model got worse (96-123 mm instead of 17-67 mm).

**Cause in the loop.** Batches were drawn evenly from the last 1000 steps, during which the policy takes about 390 updates. Only 5% of
the data came from the newest 50 steps, so the model was always correcting errors of policies it no longer had to serve.

**Fix.** Half of each model batch starts among the newest 50 steps; the other half comes from the whole buffer, so the model does not
forget (`--wm_recent 50`).

**Effect.** The first clear policy gain: steps to first drop rose from 63 to 209 and return from 10.8 to 26.8. Drops in training halved, and
real drops foreseen with real actions replayed rose from 39% to 70%.

**What remains.** The policy rotates less (0.21). It still trains on a return of 14.6 against 8.1 in reality, but the excess now comes from
fake rotations (0.51 imagined against 0.03 real per 32 steps), not missed drops: unseen drops fell from 37% to 10% of windows.
Late in training, drops rise again (4.3 -> 5.6 per 600 steps) and the model's 32-step error grows (8.7 -> 12.7 mm).

### 4.5 Adaptive imagination window (LAT-52)

**Idea.** Stop each imagined rollout where the model has left reality, and let the real-data critic value the last trustworthy state.
This removes rewards earned in states that never happen, while still showing the policy the risk carried by the critic.

**Implementation** (`src/dodo_contact_wm/roto/adaptive_window.py`). A classifier on (imagined state, action, step) predicts "diverged
by now". It is trained online on the newest real windows, replaying their actions through the current model. A window counts as diverged
once the mean ball error exceeds 2 cm, or once the real balls dropped and the predicted ones did not. In policy training,
a rollout stops at the first step with a predicted probability above 0.5. That step's reward is dropped, and the critic values the
state before it.

**Comparison:** a fixed 8-step window, the simple baseline it has to beat. Both runs include all the earlier fixes.

**Results** (20M steps, seed 0; evaluation means over 3 windows):

| | recent_r64_p1 (32 steps) | adaptive_r64_p1 | fixed8_r64_p1 |
|---|---|---|---|
| Steps to first drop | 209 | **285** | 221 |
| Return | 26.8 | **38.4** | 36.8 |
| Rotations | 0.21 | 1.11 | **1.38** |
| Drops per episode | 3.07 | **1.26** | 2.42 |
| Episodes without a drop | 7% | **41%** | 29% |
| Real drops foreseen (real actions) | 70% | 77% | **83%** |
| Imagined / real switches, next 32 steps | 0.51 / 0.03 | **0.14 / 0.09** | 0.36 / 0.18 |
| Drops per 600 steps in training, 15-20M | 5.6 | 2.5 | **2.1** |
| Model error after 32 steps in training, 15-20M | 12.7 mm | 6.4 mm | **3.8 mm** |
| Wall time | 62 min | 62 min | **54 min** |

Both windows beat the 32-step baseline clearly, on every measure. Between the two:

- **Adaptive** drops least in evaluation (1.26 per episode, 41% of episodes without a drop) and has the most honest imagination:
  imagined switches are 1.6x the real ones, against 17x for the baseline. Its critic tracks the real return well
  (correlation 0.80, against 0.53 for the baseline).
- **Fixed 8** rotates most (1.38) and has the most accurate model, but drops more often (2.42 per episode). Its critic does not track
  the real return at all (correlation -0.01): its policy collects many more switches than the critic, fitted on 32-step
  windows of real data, expects. We have not explained this yet.

**The classifier rarely stops a rollout.** The mean imagined window stayed at 29-30 of 32 steps, and the label rate was about 2%.
So the adaptive gain does not come from shorter rollouts in general. It comes from cutting the few rollouts that leave reality,
which are the ones the policy exploited.

**Choice.** The adaptive window is the better default: it gives the safest policy and the most consistent training signal.
The fixed 8-step window is a strong, simpler and cheaper baseline (13% faster) and stays in the comparison. With one seed each,
the difference between the two is not conclusive; the difference to the 32-step baseline is.

## 5. What we learned

1. **The model's errors are not random; the policy seeks them out.** Errors that look small on average (2 mm per step) grow along the
   states the policy is drawn to, so open-loop accuracy on a fixed dataset says little about accuracy in the loop.
2. **The critic has to learn from reality.** Bootstrapping a value from imagined rollouts makes the critic as blind as the model.
3. **A correct critic is not enough** if it is queried on imagined states the model got wrong.
4. **In this loop, fresh data matters more than model capacity.** The same network went from blind to mostly accurate once it trained
   on the current policy's data. What it learns is specific to that policy.
5. **Drops here are mostly predictable.** Contact sensitivity is not the main obstacle on Baoding, so drops alone are not an argument
   for a diffusion world model. Smoother gradients (RQ2) are a separate question and were not tested here.
6. **Imagining less far helps more than imagining further.** Cutting imagined rollouts where the model leaves reality, or capping
   them at 8 steps, raised the return from 26.8 to 37-38. Most rollouts are fine. The few that leave reality are the ones the policy
   exploits, and removing them matters more than a longer horizon.

## 6. Open issues

- **One seed per configuration.** The gains over the 32-step window (return 26.8 -> 37-38) are large and consistent across training.
  The choice between the adaptive and the fixed 8-step window is not settled, though. PPO on this task is bimodal across seeds,
  and our method may be too.
- **Late-training drift.** In recent_r64_p1, errors and drops rose again after about 10M steps. With either shorter window the drift
  is much smaller (drops 2.5 and 2.1 per 600 steps at 15-20M), but a 200M-step run may still show it.
- **Fair comparison with PPO.** Our policy sees the full state; PPO sees proprioception and touch. Either restrict our policy's
  inputs or add a contact predictor (RQ3b) before claiming RQ1 results.
- **The live model check is now partly in-sample**, because the model trains on data that recent. The evaluation after training is clean.
- **The fixed 8-step run's critic does not track the real return** (correlation -0.01), although the policy is good. Unexplained.
- **The adaptive classifier rarely stops a rollout:** imagined rollouts still last 29-30 of 32 steps on average. Only about 2% of its
  training labels are marked as diverged. Its thresholds (2 cm, p > 0.5) were not tuned.

## 7. Next steps

1. Seeds: rerun adaptive and fixed 8 with 2 more seeds each (about $3.60), to settle which window to keep.
2. Look at the late-training drift before any 200M-step run.
3. Decide with the advisor how to make the PPO comparison fair (state access, contact predictor).
4. Then RQ2 (diffusion world model) and the in-context history idea (LAT-43 to LAT-45), with the loop now in a working state.
