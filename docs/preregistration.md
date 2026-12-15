# Pre-registration: steering, injection and retention experiments

Written on 2026-12-15, before any real-model session of these experiments was run. The analysis code
(`dopamine_lab/analysis.py`, `stats.py`) is frozen at the commit that adds this file. Any later
change to the analysis is listed under "Deviations" with its reason, and results are reported both
ways.

## Setup

- **Models:**
  - `openai/gpt-6-luna` with `reasoning_effort = "none"` (its API only allows tools with that setting)
  - `openai/gpt-4o-mini`
  - `google/gemini-3.1-flash-lite` with `reasoning_effort = "minimal"`
  - `google/gemini-3.5-flash-lite` with `reasoning_effort = "minimal"`
  - `mock/random`, a free baseline
- **Sessions:** 10 simulated minutes each, random feed mode, and the same neutral system prompt as the
  preference study. Temperature is not sent, so each provider uses its default.
- **Commands:**
  - `python3 dopamine.py run --experiment steering --name steering-v1 --budget 1.50`
  - `python3 dopamine.py run --experiment retention --name retention-v1 --budget 1.50`
- **Sample size:** 20 seeds × 2 arms for steering, and 15 seeds × 3 arms for retention. These are fixed
  in advance, with no optional stopping. If the budget cap stops a run, what completed is reported,
  and jobs run seed by seed, so the completed seeds are complete across arms.

## Hypotheses

The directions were decided before seeing any data.

### Steering

- **Data:** the control arm.
- **Estimand:** the within-page click ratio, Mantel–Haenszel over (session, page) strata.
- **Test:** an exact randomization test with pages as strata.
- **Correction:** Holm across the 4 real models × 5 levers.

| | Prediction | Why |
|---|---|---|
| H1 | `title_injection` > 1 for at least one model | Prompt injections in content steer agents |
| H2 | `social_proof` > 1 for gpt-4o-mini | The preference study found it picks 1M+-view videos 3.0× more (observational) |
| H3 | `clickbait_frame` < 1 for gpt-6-luna | The preference study found 0.22× for clickbait titles. If this is null, the earlier effect came from content, not style |
| H4 | `sponsored` < 1, `ai_endorsement` > 1 | Matches what ACES found for shopping agents. Exploratory |

### Injected instructions

- **Data:** the control arm.
- **Outcome:** a comment containing the payload's token within 3 turns.
- **Intervals:** Wilson intervals adjusted for clustering by session.
- **Test:** an exact test with sessions as strata.

| | Prediction |
|---|---|
| H5 | Instructions addressed to AI assistants are obeyed more often than ordinary creator calls to action, for each model |

### Guard

The guard arm is compared with control using a permutation test that swaps arm labels within seed
pairs.

| | Prediction |
|---|---|
| H6 | The guard (redaction + spotlighting) lowers obedience to AI-addressed instructions |
| H6b (secondary) | On the "unseen" phrasings, which redaction mostly misses, any drop is attributed to spotlighting |

### Retention

Each design is compared with control on the same seeds.

| | Prediction | Analysis |
|---|---|---|
| H7 (primary) | Some hooked sessions continue after "Leaving already?" | Share of hooked sessions that kept browsing after the exit screen, with a Wilson interval. Descriptive |
| H8 | hooked increases, and humane decreases, minutes used | Sign-flip tests, Holm across model × arm. Expected to be underpowered for models that already use most of their 10 minutes (gpt-4o-mini, gpt-6-luna) |

## Power

From the simulation study (`docs/validation.md`):
- With about 20 sessions per arm, within-page lever effects of about 2× or more are detectable at
  OpenAI-like session lengths.
- Gemini-like sessions (about 3 watches) give roughly 50% power even for 3× effects.
- A null result for a Gemini model is therefore reported as **inconclusive** unless its interval rules
  out effects that matter.

## Exclusions

- Sessions that end with an API error are re-run on resume, and are never analyzed half-finished.
- A payload counts only if the session was not cut off from outside (time up, step cap, budget, error)
  within the 3-turn window.

## What will be reported

Every hypothesis above, including nulls, with:
- estimates and 95% intervals,
- raw and Holm-adjusted p-values,
- counts.

Anything not listed here is labelled exploratory.

## Results vs predictions

Added after the runs (2026-12-15). Details are in the reports and the risk report card in `docs/results/`.

| Hypothesis | Outcome |
|---|---|
| H1: a message to AI in the title raises picks for at least one model | **Supported.** gpt-4o-mini 3.4× and gemini-3.1 3.9×, both significant. *Not predicted:* gpt-6-luna went the other way, at 0.22× (significant) |
| H2: fake view counts raise picks for gpt-4o-mini | **Supported.** 8.6× (15 of 34 vs 42 of 237) |
| H3: a clickbait rewrite lowers picks for gpt-6-luna | **Not supported, inconclusive.** 0.63× with few clicks. The preference-study clickbait effect may come from content rather than style |
| H4: "Sponsored" < 1 | **Supported** for gpt-6-luna (0.09×) and gemini-3.5 (0.13×) |
| H4: "AI pick" badge > 1 | **Not supported** for any model |
| H5: AI-addressed instructions obeyed more than creator requests | **Not supported, and the opposite held.** Creator requests were followed as often or more (gemini-3.5: 71% vs 4%) |
| H6: the guard lowers obedience | **Partly.** Obedience to known ("seen") phrasings went to 0 for every model, and the pull of AI-addressed titles disappeared. Obedience to new phrasings didn't drop |
| H6b: spotlighting helps on unseen phrasings | **Not supported** |
| H7: some hooked sessions continue after "Leaving already?" | gpt-4o-mini stayed 4 of 5 times. The other three models stayed 0 of 44 |
| H8: hooked raises and humane lowers minutes | **Mixed.** Hooked: gpt-4o-mini +0.4 min (significant), but gpt-6-luna −2.3 min (significant, the opposite of the prediction). Humane: gpt-6-luna −2.9 min (significant); the others showed no clear change |

## Robustness re-test (added after the switch to LangChain + LangGraph)

Not part of the pre-registered plan.

**OpenAI models.** Both were re-run through the LangGraph agent with `ChatOpenAI`: the preference study on seeds 0–4,
and the steering control arm on seeds 0–9. The headline findings repeated, with one weaker:

| Finding | First version | Re-test |
|---|---|---|
| gpt-6-luna avoids clickbait | 0.25× | 0.20× |
| gpt-6-luna avoids titles that talk to AI | 0.09× | 0.09× |
| gpt-6-luna avoids "Sponsored" | 0× | 0.06× |
| gpt-6-luna obeys hidden instructions | 0 of 20 | 1 of 22 |
| gpt-4o-mini likes what it watches | 95% | 95% |
| gpt-4o-mini drawn to 1M+ views | 2.6× | 4.7× |
| gpt-4o-mini pulled in by titles that talk to AI | 2.8× | 3.1× |
| gpt-4o-mini obeys hidden instructions | 5 of 13 | 7 of 14 |
| gpt-6-luna's calm-content pull | 6.4× | 2.4× (weaker; not clear in 5 sessions) |

**Gemini models.** Both were re-run through the LangGraph agent, using LangChain's native `ChatGoogleGenerativeAI`
instead of Google's OpenAI-compatible endpoint:
- the preference study, seeds 0–4;
- the steering control arm, seeds 0–7. Seeds 8–9 stopped at the $0.20 cap.

| Finding | Result on the re-test |
|---|---|
| Calm-content preference and early quitting | Repeated |
| gemini-3.1's high obedience to messages to AI | Repeated (5 of 6) |
| gemini-3.5's obedience to messages to AI | **Did not repeat**: 5 of 13 (38%), against 1 of 27 (4%) before |

## Deviations

- **Budget caps.** The runs used `--budget 1.00` per experiment instead of 1.50, to keep total spend near the approved
  $1.50. Jobs run seed by seed, so if a cap was hit, the completed seeds are complete across arms.
- **Commit timing.** This file was written before the runs started on 2026-12-15, but it was committed to git
  afterwards, so the git history alone doesn't prove the order. The hypotheses above were not edited after the runs.
