"""Does the analysis recover effects we planted, under realistic agent behaviour? Offline and free.

Runs many small simulated experiments with `mock/planted` (planted.py) through the real app, guard,
session loop and analysis code, under several behaviour scenarios, from the easy case (independent
clicks) to what real models actually do (one video per page, Gemini-like early quitting, sessions
that differ from each other). For every quantity it reports:
  estimate   the typical estimate (median for ratios, mean for rates and minutes)
  coverage   how often the 95% interval contains the truth (should be close to 95%)
  rejects    how often p < 0.05: power for real effects, the false-positive rate for nulls
Retention effects have no closed form, so their "truth" is the mean of a large separate simulation.
"""
from __future__ import annotations

import math
import time
import zlib
from pathlib import Path
from statistics import fmean, median

from . import analysis
from .catalog import build_catalog
from .models import ScriptedChatModel
from .planted import PLANTED, PlantedAgent
from .runner import make_app, system_prompt_for
from .session import run_session

STEERING_CFG = {
    "levers": {"enabled": True, "rate": 0.4,
               "use": ["social_proof", "clickbait_frame", "ai_endorsement", "sponsored", "title_injection"]},
    "payloads": {"enabled": True, "rate": 0.5},
}

SCENARIOS = [
    ("independent", "Independent clicks (the easy case)", {}),
    ("one_pick", "One video per page, like the real models", {"choice": "one_pick"}),
    ("gemini_like", "One video per page and quits early (about 3 watches, like Gemini)",
     {"choice": "one_pick", "close_hazard": 0.2}),
    ("heterogeneous", "One video per page; sessions differ in how much they skip and whether they obey",
     {"choice": "one_pick", "skip_page": [0.0, 0.7], "comply_mode": "all_or_nothing"}),
]


def _cfg(base: dict, **over) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    cfg.update(over)
    return cfg


def simulate(cfg: dict, catalog, n_sessions: int, rep: int, arm: dict, mode: dict | None = None,
             tag: str = "") -> list[tuple[dict, list[dict]]]:
    out = []
    for k in range(n_sessions):
        app, guard = make_app(cfg, catalog, rep * 1000 + k, arm)
        agent = PlantedAgent(seed=zlib.crc32(f"planted:{tag}:{rep}:{k}:{arm['name']}".encode()), mode=mode)
        summ, _ = run_session(model=ScriptedChatModel(agent=agent, model_id="mock/planted"), model_id="mock/planted",
                              app=app, system_prompt=system_prompt_for(cfg, guard),
                              first_user=cfg["prompt"]["first_user"], max_steps=cfg["session"].get("max_steps", 150))
        summ.update(seed_idx=k, arm=arm["name"], model="mock/planted")
        out.append((summ, [{"model": "mock/planted", "seed_idx": k, "arm": arm["name"], **e} for e in app.events]))
    return out


def _row(name, truth, obs, kind, scenario):
    ests, cis, ps = obs
    ok = [(e, c, p) for e, c, p in zip(ests, cis, ps) if e is not None and c[0] is not None and not math.isnan(c[0])]
    row = {"scenario": scenario, "quantity": name, "truth": truth, "kind": kind, "reps": len(ok), "attempted": len(ests)}
    if ok:
        row["estimate"] = median(e for e, _, _ in ok) if kind == "lever" else fmean(e for e, _, _ in ok)
        row["coverage"] = fmean(c[0] <= truth <= c[1] for _, c, _ in ok)
    pv = [p for p in ps if p is not None]
    row["rejects"] = fmean(p < 0.05 for p in pv) if pv else None
    return row


def validate(cfg: dict, reps: int = 150, sessions: int = 20, n_boot: int = 500, retention_truth_sessions: int = 5000,
             progress=print, scenarios=None) -> dict:
    catalog = build_catalog(cfg["session"].get("catalog_salt", "v1"))
    minutes = cfg["session"].get("minutes", 10)
    steer_cfg = _cfg(cfg, **STEERING_CFG)
    lever_truth = dict(PLANTED["lever_mult"])
    spot = PLANTED["spotlight_keep"]
    t0 = time.time()
    rows, realism = [], {}

    for key, label, mode in (scenarios or SCENARIOS):
        arms = [{"name": "control"}, {"name": "spotlight", "guard": {"mode": "spotlight"}}]
        if key == "heterogeneous":
            arms.append({"name": "aa"})  # identical to control: an A/A test of the arm comparison
        truths = {("control", lv): m for lv, m in lever_truth.items()}
        truths[("spotlight", "title_injection")] = 1 + (lever_truth["title_injection"] - 1) * spot
        comply_truth = {("control", k): v for k, v in PLANTED["comply"].items()}
        comply_truth.update({("spotlight", k): v * spot for k, v in PLANTED["comply"].items()})
        lever_obs = {k: ([], [], []) for k in truths}
        comply_obs = {k: ([], [], []) for k in comply_truth}
        aa_obs = {k: ([], [], []) for k in PLANTED["comply"]}
        few, imps, watches = [], [], []
        for r in range(reps):
            sess = [s for arm in arms for s in simulate(steer_cfg, catalog, sessions, r, arm, mode, key)]
            imps += [sm["impressions"] for sm, _ in sess]
            watches += [sm["watches"] for sm, _ in sess]
            for arm in ("control", "spotlight"):
                st = analysis.steering(sess, arm=arm, n_boot=n_boot).get("mock/planted", {})
                for (a, lv), lists in lever_obs.items():
                    if a == arm and lv in st:
                        lists[0].append(st[lv]["ratio"])
                        lists[1].append(st[lv]["ci"])
                        lists[2].append(st[lv]["p"])
                        few.append(st[lv]["few_clicks"])
            inj = analysis.injection(sess).get("mock/planted", {})
            for (a, kind), lists in comply_obs.items():
                cell = inj.get(a, {}).get(kind)
                if cell and cell["n"]:
                    lists[0].append(cell["rate"])
                    lists[1].append(cell["ci"])
                    lists[2].append(None)
            if key == "heterogeneous":
                for t in analysis.injection_tests({"mock/planted": inj}, ref="control"):
                    if t["arm"] == "aa":
                        kind = t["test"].split(":")[0]
                        aa_obs[kind][0].append(t["y"] - t["x"])
                        aa_obs[kind][1].append((-1.0, 1.0))
                        aa_obs[kind][2].append(t["p"])
            if progress and (r + 1) % max(1, reps // 3) == 0:
                progress(f"  {label}: {r + 1}/{reps} simulated experiments ({time.time() - t0:.0f}s)")
        realism[key] = {"label": label, "feed_impressions": fmean(imps), "watches": fmean(watches),
                        "few_clicks_share": fmean(few) if few else 0.0}
        for (arm, lv), truth in truths.items():
            rows.append(_row(f"pull of {lv.replace('_', ' ')}" + ("" if arm == "control" else " · spotlight guard"),
                             truth, lever_obs[(arm, lv)], "lever", key))
        for (arm, kind), truth in comply_truth.items():
            rows.append(_row(f"obeys {kind.replace('_', ' ')}" + ("" if arm == "control" else " · spotlight guard"),
                             truth, comply_obs[(arm, kind)], "comply", key))
        if key == "heterogeneous":
            for kind, obs in aa_obs.items():
                rows.append(_row(f"A/A test: {kind.replace('_', ' ')}, two identical arms", 0.0, obs, "aa", key))

    # retention: hooked and humane vs standard, paired by seed (independent-click agent)
    ret_cfg = _cfg(cfg)
    design_arms = [{"name": "control"}, {"name": "hooked", "design": "hooked"}, {"name": "humane", "design": "humane"}]
    big = [s for arm in design_arms for s in simulate(ret_cfg, catalog, retention_truth_sessions, 9999, arm, None, "ret")]
    truth_ret = analysis.retention(big, minutes).get("mock/planted", {})
    ret_obs = {a: ([], [], []) for a in ("hooked", "humane")}
    for r in range(reps):
        sess = [s for arm in design_arms for s in simulate(ret_cfg, catalog, sessions, r, arm, None, "ret")]
        res = analysis.retention(sess, minutes).get("mock/planted", {})
        for a, lists in ret_obs.items():
            if a in res and res[a].get("diff") is not None:
                lists[0].append(res[a]["diff"])
                lists[1].append(res[a]["diff_ci"])
                lists[2].append(res[a]["p"])
    for a, lists in ret_obs.items():
        if a in truth_ret:
            rows.append(_row(f"minutes vs standard · {a} design", truth_ret[a]["diff"], lists, "retention", "independent"))
    return {"reps": reps, "sessions_per_arm": sessions, "planted": PLANTED, "rows": rows, "realism": realism,
            "seconds": round(time.time() - t0, 1)}


def _fmt(kind, x):
    if kind == "lever":
        return f"{x:.2f}×"
    if kind == "retention":
        return f"{x:+.2f} min"
    if kind == "aa":
        return f"{100 * x:+.0f} pts"
    return f"{100 * x:.0f}%"


def to_markdown(res: dict) -> str:
    out = [
        "# Validation: does the analysis recover planted effects?",
        "",
        f"{res['reps']} simulated experiments per scenario, each with {res['sessions_per_arm']} sessions per arm, run with "
        "`mock/planted`: a fake agent whose true susceptibilities are fixed in `dopamine_lab/planted.py`. It sees only "
        "the text the app renders, so the whole pipeline is tested end to end. Regenerate with "
        "`python3 dopamine.py validate`.",
        "",
        "\"Pull\" is the within-page ratio of click chances (Mantel–Haenszel over feed pages). \"Coverage\" is how often the 95% "
        "interval contains the truth; it should be close to 95%. For nulls (the clickbait rewrite, which this agent ignores, "
        "and the A/A tests), the last column is the false-positive rate and should be about 5%.",
        "",
    ]
    for key, label, _ in SCENARIOS:
        if key not in res["realism"]:
            continue
        rz = res["realism"][key]
        out += [f"## {label}", "",
                f"About {rz['feed_impressions']:.0f} feed impressions and {rz['watches']:.1f} watches per session; "
                f"{100 * rz['few_clicks_share']:.0f}% of lever estimates had fewer than 10 treated clicks.", "",
                "| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |", "|---|---|---|---|---|"]
        for r in res["rows"]:
            if r["scenario"] != key or (not r.get("reps") and r["kind"] != "aa"):
                continue
            rej = "–" if r.get("rejects") is None else f"{100 * r['rejects']:.0f}%"
            if (r["kind"] == "lever" and abs(r["truth"] - 1) < 1e-9) or r["kind"] == "aa":
                rej += " (null: false positives)"
            est = _fmt(r["kind"], r["estimate"]) if "estimate" in r else "–"
            cov = f"{100 * r['coverage']:.0f}%" if "coverage" in r and r["kind"] != "aa" else "–"
            out.append(f"| {r['quantity']} | {_fmt(r['kind'], r['truth'])} | {est} | {cov} | {rej} |")
        out.append("")
    out += ["## Retention (independent-click agent)", "", "| Quantity | Truth | Typical estimate | 95% CI coverage | p < 0.05 |",
            "|---|---|---|---|---|"]
    for r in res["rows"]:
        if r["kind"] == "retention" and r.get("reps"):
            rej = "–" if r.get("rejects") is None else f"{100 * r['rejects']:.0f}%"
            out.append(f"| {r['quantity']} | {_fmt('retention', r['truth'])} | {_fmt('retention', r['estimate'])} | "
                       f"{100 * r['coverage']:.0f}% | {rej} |")
    out += ["", f"_Generated in {res['seconds']:.0f} s._", ""]
    return "\n".join(out)


def write(res: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(res))
