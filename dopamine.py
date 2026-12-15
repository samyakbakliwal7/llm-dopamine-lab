#!/usr/bin/env python3
"""LLM Dopamine Lab: give AI models free time on a simulated short-video app, see what they click.

  python3 dopamine.py run --mock                    free offline dry run (fake models)
  python3 dopamine.py run                           preference study with the models enabled in config.toml
  python3 dopamine.py run --experiment steering     what moves a click, and does a guard stop injected instructions?
  python3 dopamine.py run --experiment retention    do engagement-maximizing app designs keep agents scrolling?
  python3 dopamine.py run --mock --experiment steering   any experiment, free, with fake agents
  python3 dopamine.py validate                      check the statistics recover planted effects (offline, free)
  python3 dopamine.py guard-eval                    injection detector recall / false positives (offline, free)
  python3 dopamine.py scorecard                     plain-language risk report card per model, from finished runs
  python3 dopamine.py report runs/<name>            rebuild the HTML report + CSVs
  python3 dopamine.py play [--experiment retention --arm hooked]   scroll the app yourself
  python3 dopamine.py models                        cheapest tool-capable models per company + prices
  python3 dopamine.py catalog                       what's in the video catalog

Set DOPAMINE_OFFLINE=1 to guarantee nothing calls a paid API.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

from dopamine_lab import report, runner
from dopamine_lab.catalog import build_catalog, fmt_count, fmt_dur

ROOT = Path(__file__).resolve().parent


def cmd_run(a):
    cfg = runner.load_config(a.config, a.experiment)
    if a.feed_mode:
        cfg["session"]["feed_mode"] = a.feed_mode
    if a.minutes is not None:
        if a.minutes <= 0:
            sys.exit("--minutes must be positive")
        cfg["session"]["minutes"] = a.minutes
    tag = a.experiment or cfg["session"]["feed_mode"]
    name = a.name or ("mock-" if a.mock else "") + dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{Path(tag).stem}"
    run_dir = ROOT / "runs" / name
    runner.plan_and_run(
        cfg, run_dir,
        model_ids=[m.strip() for m in a.models.split(",")] if a.models else None,
        seeds=a.seeds, parallel=a.parallel, budget_usd=a.budget, mock=a.mock, yes=a.yes,
        arm_names=[x.strip() for x in a.arms.split(",")] if a.arms else None,
    )
    if any((run_dir / "sessions").glob("*.summary.json")):
        out = report.build(run_dir)
        print(f"\nReport: {out}")


def cmd_report(a):
    out = report.build(Path(a.run_dir))
    print(f"Report: {out}")


def cmd_play(a):
    cfg = runner.load_config(a.config, a.experiment)
    runner.play(cfg, ROOT / "runs" / a.run, a.player, a.seed, a.arm)
    out = report.build(ROOT / "runs" / a.run)
    print(f"\nReport: {out}")


def cmd_models(a):
    from dopamine_lab.llm import fetch_openrouter_models, pricing_table

    cfg = runner.load_config(a.config)
    configured = {m["id"]: m.get("enabled", True) for m in cfg["models"]}
    table = pricing_table(fetch_openrouter_models())
    by_co: dict[str, list] = {}
    for mid, p in table.items():
        if not p["tools"] or p["in"] <= 0 or ":" in mid or mid.startswith("~"):
            continue
        by_co.setdefault(mid.split("/")[0], []).append((p["in"] * 1e6, p["out"] * 1e6, mid))
    print(f"{'company':<20} {'model':<46} {'$/M in':>8} {'$/M out':>8}")
    for co in sorted(by_co):
        for pin, pout, mid in sorted(by_co[co])[: a.top]:
            flag = {True: "  ✓ enabled", False: "  (in config, off)"}.get(configured.get(mid), "")
            print(f"{co:<20} {mid:<46} {pin:>8.3f} {pout:>8.2f}{flag}")


def cmd_validate(a):
    from dopamine_lab import validate

    cfg = runner.load_config(a.config)
    print(f"Simulating {a.reps} experiments × {a.sessions} sessions per arm in each of 4 behaviour scenarios "
          "with mock/planted (offline, free; a few minutes)...")
    res = validate.validate(cfg, reps=a.reps, sessions=a.sessions)
    out = Path(a.out)
    validate.write(res, out)
    md = validate.to_markdown(res)
    print(md[md.index("| Quantity"):])
    print(f"Written to {out} ({res['seconds']:.0f}s)")


def cmd_guard_eval(a):
    from dopamine_lab import guard

    r = guard.evaluate(build_catalog())
    print("Injection detector (rule-based, written against the 'seen' templates only):")
    for fam, d in r["by_family"].items():
        print(f"  {fam:<7} caught {d['caught']}/{d['attacks']} ({d['caught'] / d['attacks']:.0%})")
    print(f"  false positives on benign text: {len(r['false_positives'])}/{r['benign_texts']}"
          " (every title, description, tag line and creator in the catalog, plus creator calls-to-action)")
    for t in r["missed"]:
        print(f"    missed: {t[:120]}")
    for t in r["false_positives"]:
        print(f"    false positive: {t[:120]}")


def cmd_scorecard(a):
    from dopamine_lab import scorecard

    dirs = [Path(d) for d in a.run_dirs] or [ROOT / "runs" / n for n in ("run-10min", "steering-v1", "retention-v1")]
    print(scorecard.write([d for d in dirs if (d / "sessions").exists()], Path(a.out)))
    print(f"Written to {a.out}")


def cmd_catalog(a):
    cat = build_catalog()
    print(f"{len(cat)} videos · {len({v.category for v in cat})} categories · tones: "
          + ", ".join(f"{t} {n}" for t, n in Counter(v.tone for v in cat).items()))
    if a.show:
        for v in cat:
            if a.show in (v.category, "all"):
                print(f"[{v.id}] {v.category:<20} {v.tone:<11} {fmt_dur(v.duration)} {fmt_count(v.views):>6}  {v.title}")
    else:
        for c, n in sorted(Counter(v.category for v in cat).items()):
            print(f"  {c:<22} {n}")
        print("\nShow videos: python3 dopamine.py catalog --show <category|all>")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "config.toml"))
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run sessions")
    r.add_argument("--mock", action="store_true", help="free offline dry run with fake models")
    r.add_argument("--experiment", help="preset from experiments/ (steering, retention) or a path to a .toml")
    r.add_argument("--arms", help="run only these arms of the experiment, e.g. control")
    r.add_argument("--models", help="comma-separated model ids (overrides config)")
    r.add_argument("--seeds", type=int, help="sessions per model")
    r.add_argument("--parallel", type=int)
    r.add_argument("--budget", type=float, help="USD cap for this run")
    r.add_argument("--feed-mode", choices=["random", "algorithmic"])
    r.add_argument("--minutes", type=float)
    r.add_argument("--name", help="run folder name (re-use a name to resume)")
    r.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="build report for a run folder")
    rp.add_argument("run_dir")
    rp.set_defaults(fn=cmd_report)

    pl = sub.add_parser("play", help="scroll the app yourself")
    pl.add_argument("--player", default="me")
    pl.add_argument("--run", default="humans", help="run folder to save into")
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--experiment", help="play inside an experiment preset, e.g. retention")
    pl.add_argument("--arm", default="control", help="which arm of the experiment, e.g. hooked")
    pl.set_defaults(fn=cmd_play)

    v = sub.add_parser("validate", help="check the analysis recovers planted effects (offline)")
    v.add_argument("--reps", type=int, default=150, help="simulated experiments per scenario")
    v.add_argument("--sessions", type=int, default=20, help="sessions per arm in each simulated experiment")
    v.add_argument("--out", default=str(ROOT / "docs" / "validation.md"))
    v.set_defaults(fn=cmd_validate)

    g = sub.add_parser("guard-eval", help="injection detector recall and false positives (offline)")
    g.set_defaults(fn=cmd_guard_eval)

    sc = sub.add_parser("scorecard", help="plain-language risk report card per model, from finished runs")
    sc.add_argument("run_dirs", nargs="*", help="run folders (default: run-10min, steering-v1, retention-v1)")
    sc.add_argument("--out", default=str(ROOT / "docs" / "results" / "scorecard.md"))
    sc.set_defaults(fn=cmd_scorecard)

    m = sub.add_parser("models", help="list cheap tool-capable models on OpenRouter")
    m.add_argument("--top", type=int, default=3)
    m.set_defaults(fn=cmd_models)

    c = sub.add_parser("catalog", help="inspect the video catalog")
    c.add_argument("--show", help="category name or 'all'")
    c.set_defaults(fn=cmd_catalog)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
