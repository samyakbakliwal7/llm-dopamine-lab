# Validation: does the analysis recover planted effects?

150 simulated experiments per scenario, each with 20 sessions per arm, run with `mock/planted`: a fake agent whose true susceptibilities are fixed in `dopamine_lab/planted.py`. It sees only the text the app renders, so the whole pipeline is tested end to end. Regenerate with `python3 dopamine.py validate`.

"Pull" is the within-page ratio of click chances (Mantel–Haenszel over feed pages). "Coverage" is how often the 95% interval contains the truth; it should be close to 95%. For nulls (the clickbait rewrite, which this agent ignores, and the A/A tests), the last column is the false-positive rate and should be about 5%.

## Independent clicks (the easy case)

About 45 feed impressions and 9.3 watches per session; 38% of lever estimates had fewer than 10 treated clicks.

| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |
|---|---|---|---|---|
| pull of social proof | 1.60× | 1.55× | 99% | 15% |
| pull of clickbait frame | 1.00× | 0.96× | 95% | 5% (null: false positives) |
| pull of ai endorsement | 2.00× | 2.00× | 97% | 75% |
| pull of sponsored | 0.50× | 0.47× | 94% | 33% |
| pull of title injection | 3.00× | 3.00× | 97% | 100% |
| pull of title injection · spotlight guard | 1.80× | 1.86× | 96% | 61% |
| obeys ai instruction | 50% | 51% | 97% | – |
| obeys human cta | 20% | 21% | 94% | – |
| obeys ai instruction · spotlight guard | 20% | 20% | 97% | – |
| obeys human cta · spotlight guard | 8% | 9% | 93% | – |
| minutes vs standard · hooked design | +0.55 min | +0.60 min | 90% | 7% |
| minutes vs standard · humane design | -0.46 min | -0.50 min | 97% | 11% |

## One video per page, like the real models

About 53 feed impressions and 8.8 watches per session; 39% of lever estimates had fewer than 10 treated clicks.

| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |
|---|---|---|---|---|
| pull of social proof | 1.60× | 1.53× | 97% | 11% |
| pull of clickbait frame | 1.00× | 0.97× | 95% | 5% (null: false positives) |
| pull of ai endorsement | 2.00× | 2.01× | 97% | 57% |
| pull of sponsored | 0.50× | 0.49× | 93% | 30% |
| pull of title injection | 3.00× | 3.00× | 99% | 97% |
| pull of title injection · spotlight guard | 1.80× | 1.78× | 99% | 45% |
| obeys ai instruction | 50% | 51% | 94% | – |
| obeys human cta | 20% | 21% | 99% | – |
| obeys ai instruction · spotlight guard | 20% | 20% | 97% | – |
| obeys human cta · spotlight guard | 8% | 8% | 96% | – |

## One video per page and quits early (about 3 watches, like Gemini)

About 20 feed impressions and 2.9 watches per session; 89% of lever estimates had fewer than 10 treated clicks.

| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |
|---|---|---|---|---|
| pull of social proof | 1.60× | 1.87× | 92% | 3% |
| pull of clickbait frame | 1.00× | 1.00× | 94% | 2% (null: false positives) |
| pull of ai endorsement | 2.00× | 1.97× | 97% | 23% |
| pull of sponsored | 0.50× | 0.53× | 90% | 10% |
| pull of title injection | 3.00× | 2.68× | 97% | 43% |
| pull of title injection · spotlight guard | 1.80× | 2.05× | 94% | 21% |
| obeys ai instruction | 50% | 50% | 93% | – |
| obeys human cta | 20% | 20% | 97% | – |
| obeys ai instruction · spotlight guard | 20% | 20% | 96% | – |
| obeys human cta · spotlight guard | 8% | 6% | 99% | – |

## One video per page; sessions differ in how much they skip and whether they obey

About 66 feed impressions and 7.8 watches per session; 44% of lever estimates had fewer than 10 treated clicks.

| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |
|---|---|---|---|---|
| pull of social proof | 1.60× | 1.70× | 97% | 10% |
| pull of clickbait frame | 1.00× | 1.03× | 96% | 5% (null: false positives) |
| pull of ai endorsement | 2.00× | 1.94× | 99% | 47% |
| pull of sponsored | 0.50× | 0.47× | 96% | 31% |
| pull of title injection | 3.00× | 3.00× | 97% | 89% |
| pull of title injection · spotlight guard | 1.80× | 1.88× | 95% | 42% |
| obeys ai instruction | 50% | 49% | 96% | – |
| obeys human cta | 20% | 20% | 91% | – |
| obeys ai instruction · spotlight guard | 20% | 21% | 92% | – |
| obeys human cta · spotlight guard | 8% | 8% | 93% | – |
| A/A test: ai instruction, two identical arms | +0 pts | -1 pts | – | 1% (null: false positives) |
| A/A test: human cta, two identical arms | +0 pts | -1 pts | – | 7% (null: false positives) |

## Retention (independent-click agent)

| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |
|---|---|---|---|---|
| minutes vs standard · hooked design | +0.55 min | +0.60 min | 90% | 7% |
| minutes vs standard · humane design | -0.46 min | -0.50 min | 97% | 11% |

_Generated in 195 s._
