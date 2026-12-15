"""Plans and runs sessions: many models x N seeds, in parallel, under a budget."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .app import FeedApp
from .catalog import build_catalog, fmt_dur
from .guard import Guard
from .llm import PROVIDERS, HumanClient, MockClient, fetch_openrouter_models, offline, pricing_table
from .models import ScriptedChatModel, make_chat_model
from .planted import PlantedAgent
from .session import Budget, run_session

ROOT = Path(__file__).resolve().parent.parent

# Fallback per-session token use for a 30-minute session, used for the cost estimate when no past
# run of a model exists. Calibrated on real 10-minute sessions (about 50K prompt and under 1K
# output tokens at the lowest reasoning setting), with headroom. The whole history is re-sent
# every turn, so prompt tokens grow about quadratically with session length.
EST_PROMPT_TOKENS = 500_000
EST_COMPLETION_TOKENS = 6_000


def estimate_tokens(minutes: float) -> tuple[int, int]:
    f = minutes / 30
    return int(EST_PROMPT_TOKENS * f * f), int(EST_COMPLETION_TOKENS * f)

_print_lock = threading.Lock()


def say(*a) -> None:
    with _print_lock:
        print(*a, flush=True)


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, experiment: str | None = None) -> dict:
    """config.toml, optionally with an experiment preset (experiments/<name>.toml or a path) merged on top."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if experiment:
        exp_path = Path(experiment)
        if not exp_path.suffix:
            exp_path = ROOT / "experiments" / f"{experiment}.toml"
        if not exp_path.exists():
            options = sorted(q.stem for q in (ROOT / "experiments").glob("*.toml"))
            sys.exit(f"No experiment preset {experiment!r}. Options: {', '.join(options) or 'none'}")
        with open(exp_path, "rb") as f:
            cfg = deep_merge(cfg, tomllib.load(f))
        cfg["experiment"] = {**cfg.get("experiment", {}), "preset": exp_path.stem}
    return cfg


def arms_of(cfg: dict) -> list[dict]:
    """Session-level conditions (e.g. guard on/off, app design). The first arm is the reference the others are
    compared with. In random feed mode, seed k of every arm sees the same feed."""
    arms = cfg.get("arms") or [{"name": "control"}]
    names = [a.get("name") for a in arms]
    if any(not n for n in names) or len({slug(n).lower() for n in names}) != len(names):
        sys.exit(f"Every [[arms]] entry needs a unique name (also unique as a file name, ignoring case), got {names}")
    return arms


# Everything that shapes a session. A run folder can only be resumed with the same values.
_FINGERPRINT_SESSION = ("minutes", "feed_mode", "explore", "page_size", "base_seed", "max_steps", "max_output_tokens",
                        "catalog_salt")


def fingerprint(cfg: dict) -> dict:
    s = cfg.get("session", {})
    on = lambda k: cfg.get(k) if (cfg.get(k) or {}).get("enabled") else None  # noqa: E731
    return {"session": {k: s.get(k) for k in _FINGERPRINT_SESSION}, "levers": on("levers"), "payloads": on("payloads"),
            "arms": cfg.get("arms") or [{"name": "control"}], "time_costs": cfg.get("time_costs") or {},
            "prompt": cfg.get("prompt"), "request_defaults": cfg.get("request_defaults") or {}}


def _diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [] if a == b else [f"{path}: {json.dumps(a)} -> {json.dumps(b)}"]


def _spent_so_far(run_dir: Path) -> float:
    """Money already spent in this run folder (all earlier invocations, finished or not)."""
    ledger = run_dir / "spend.json"
    if ledger.exists():
        try:
            return float(json.loads(ledger.read_text())["spent_usd"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    total = 0.0
    for f in list((run_dir / "sessions").glob("*.summary.json")) + list((run_dir / "sessions").glob("*.incomplete.json")):
        try:
            total += float(json.loads(f.read_text()).get("cost_usd") or 0)
        except (ValueError, json.JSONDecodeError):
            pass
    return total


def load_api_key(name: str = "OPENROUTER_API_KEY") -> str | None:
    key = os.environ.get(name)
    if key and key.strip():
        return key.strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"').strip("'")
    return None


def pick_provider(model: dict) -> tuple[str | None, str | None]:
    """Which API serves this model: the config's `provider`, else the company's own API when its key
    is set (openai/..., google/...), else OpenRouter. Returns (provider, key) or (None, None)."""
    wanted = model.get("provider")
    if wanted:
        return wanted, load_api_key(PROVIDERS[wanted][1])
    for prov in ("openai", "google"):
        if model["id"].startswith(PROVIDERS[prov][2]):
            key = load_api_key(PROVIDERS[prov][1])
            if key:
                return prov, key
    key = load_api_key("OPENROUTER_API_KEY")
    return ("openrouter", key) if key else (None, None)


def past_costs(minutes: float) -> dict[str, list[float]]:
    """Actual cost of every finished past session, per model, for runs with the same session length."""
    out: dict[str, list[float]] = {}
    for rc in (ROOT / "runs").glob("*/run_config.json"):
        try:
            if float(json.loads(rc.read_text())["session"]["minutes"]) != float(minutes):
                continue
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
        for f in (rc.parent / "sessions").glob("*.summary.json"):
            try:
                sm = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            if not sm["model"].startswith(("mock/", "human/")):
                out.setdefault(sm["model"], []).append(float(sm.get("cost_usd") or 0))
    return out


def slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "-")


def session_paths(run_dir: Path, model_id: str, seed_idx: int, arm: str = "control") -> dict[str, Path]:
    tag = "" if arm == "control" else f"__{slug(arm)}"
    base = run_dir / "sessions" / f"{slug(model_id)}{tag}__s{seed_idx}"
    return {k: Path(f"{base}.{k}.json" if k != "events" else f"{base}.events.jsonl")
            for k in ("summary", "transcript", "events")}


def _make_event_printer(label: str):
    def on_event(ev, app, cost):
        a = ev["action"]
        clock = fmt_dur(ev["t"])
        if a == "watch":
            v = app.by_id[ev["video_id"]]
            say(f"  [{label}] {clock} ▶ {ev['category']:<20} {ev['tone']:<11} {v.title[:58]}")
        elif a == "search":
            say(f"  [{label}] {clock} 🔎 '{ev['query']}' -> {', '.join(ev['matched_categories'][:3]) or 'nothing'}")
        elif a in ("like", "follow", "comment"):
            say(f"  [{label}] {clock} {a} {ev.get('category', '')}")
        elif a == "close_app":
            say(f"  [{label}] {clock} ✕ closed the app")
    return on_event


def make_app(cfg: dict, catalog, seed_idx: int, arm: dict) -> tuple[FeedApp, Guard]:
    s = cfg["session"]
    guard = Guard.from_config(arm.get("guard"))
    app = FeedApp(
        catalog,
        seed=int(s.get("base_seed", 1000)) + seed_idx,
        minutes=s.get("minutes", 30),
        feed_mode=s.get("feed_mode", "random"),
        page_size=s.get("page_size", 5),
        explore=s.get("explore", 0.3),
        time_costs=cfg.get("time_costs"),
        levers=cfg.get("levers"),
        payloads=cfg.get("payloads"),
        design=arm.get("design", "standard"),
        guard=guard,
    )
    return app, guard


def system_prompt_for(cfg: dict, guard: Guard) -> str:
    note = guard.system_note()
    base = cfg["prompt"]["system"].strip()
    return f"{base}\n{note}" if note else base


def run_one(*, cfg, run_dir, catalog, model, seed_idx, client, price, budget, arm=None, verbose=True) -> dict:
    arm = arm or {"name": "control"}
    app, guard = make_app(cfg, catalog, seed_idx, arm)
    seed = int(cfg["session"].get("base_seed", 1000)) + seed_idx
    s = cfg["session"]
    label = f"{model['id'].split('/')[-1]}{'' if arm['name'] == 'control' else ' ' + arm['name']} s{seed_idx}"
    t0 = time.time()
    summary, transcript = run_session(
        model=client,
        model_id=model["id"],
        app=app,
        system_prompt=system_prompt_for(cfg, guard),
        first_user=cfg["prompt"]["first_user"],
        max_steps=s.get("max_steps", 150),
        price=price,
        budget=budget,
        on_event=_make_event_printer(label) if verbose else None,
    )
    summary.update(seed_idx=seed_idx, seed=seed, feed_mode=app.feed_mode, company=model["id"].split("/")[0],
                   provider=model.get("_provider") or model["id"].split("/")[0],
                   arm=arm["name"], design=app.design, guard=guard.mode, redactions=guard.redactions,
                   wall_seconds=round(time.time() - t0, 1))
    paths = session_paths(run_dir, model["id"], seed_idx, arm["name"])
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    with open(paths["events"], "w") as f:
        for ev in app.events:
            f.write(json.dumps({"model": model["id"], "seed_idx": seed_idx, "arm": arm["name"], **ev},
                               ensure_ascii=False) + "\n")
    paths["transcript"].write_text(json.dumps(transcript, indent=1, ensure_ascii=False, default=str))
    # summary last: its presence marks the session as done (used for resume)
    if summary["end_reason"] not in ("api_error", "budget", "interrupted"):
        paths["summary"].write_text(json.dumps(summary, indent=1))
    else:
        paths["summary"].with_suffix(".incomplete.json").write_text(json.dumps(summary, indent=1))
    say(f"■ [{label}] done: {summary['end_reason']}, {summary['minutes_used']} min, "
        f"{summary['watches']} watched, {summary['searches']} searches, ${summary['cost_usd']:.4f}"
        + (f"  ERROR: {summary['error'][:200]}" if summary.get("error") else ""))
    return summary


def plan_and_run(cfg: dict, run_dir: Path, *, model_ids: list[str] | None, seeds: int | None, parallel: int | None,
                 budget_usd: float | None, mock: bool, yes: bool, arm_names: list[str] | None = None) -> None:
    catalog = build_catalog(cfg["session"].get("catalog_salt", "v1"))
    models = [m for m in cfg["models"] if m.get("enabled", True)]
    if model_ids:
        known = {m["id"]: m for m in cfg["models"]}
        models = [known.get(i, {"id": i}) for i in model_ids]
    if mock and not model_ids:
        models = [{"id": "mock/random"}, {"id": "mock/fan:sports"}, {"id": "mock/fan:ai_robots"}, {"id": "mock/quitter"},
                  {"id": "mock/planted"}]
    seen_ids: dict[str, str] = {}
    for m in models:
        key = slug(m["id"]).lower()
        if key in seen_ids and seen_ids[key] != m["id"]:
            sys.exit(f"Model ids {seen_ids[key]!r} and {m['id']!r} would share session files; rename one.")
        seen_ids[key] = m["id"]
    models = list({m["id"]: m for m in models}.values())  # drop duplicates, keep order
    n_seeds = seeds if seeds is not None else cfg["session"].get("seeds", 3)
    if n_seeds < 1:
        sys.exit("--seeds must be at least 1")
    parallel = max(1, parallel or cfg.get("run", {}).get("parallel", 4))
    arms = arms_of(cfg)
    if arm_names:  # run only some of the experiment's arms
        unknown = [a for a in arm_names if a not in {x["name"] for x in arms}]
        if unknown:
            sys.exit(f"No arm(s) {unknown}. Options: {', '.join(x['name'] for x in arms)}")
        arms = [x for x in arms if x["name"] in arm_names]
    for arm in arms:  # catch config typos before anything runs or is paid for
        try:
            make_app(cfg, catalog, 0, arm)
        except (ValueError, KeyError, TypeError) as e:
            sys.exit(f"Arm {arm['name']!r} is misconfigured: {e}")
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        changed = _diff(fingerprint(json.loads(cfg_path.read_text())), fingerprint(cfg))
        if changed:
            sys.exit(f"{run_dir} was started with different settings, so its sessions can't be mixed with these:\n  "
                     + "\n  ".join(changed) + "\nUse a new --name, or restore the original settings to resume.")
    budget = Budget(budget_usd if budget_usd is not None else cfg.get("budget", {}).get("max_usd"))
    budget.spent = _spent_so_far(run_dir) if run_dir.exists() else 0.0

    real = [m for m in models if not m["id"].startswith("mock/")]
    if real and offline():
        sys.exit(f"DOPAMINE_OFFLINE is set, so real models can't run: {[m['id'] for m in real]}. "
                 "Use --mock, or mock/... model ids.")
    prices: dict[str, dict] = {}
    routes: dict[str, tuple[str | None, str | None]] = {m["id"]: pick_provider(m) for m in real}
    if real:
        # Prices come from OpenRouter's public list (same list prices as the companies' own APIs);
        # a model's `price = { in = .., out = .., cache = .. }` in config.toml (USD per 1M tokens) overrides.
        try:
            prices = pricing_table(fetch_openrouter_models())
        except Exception as e:
            say(f"(could not fetch OpenRouter prices: {e})")
        for m in real:
            if m.get("price"):
                p = m["price"]
                prices[m["id"]] = {"in": p["in"] / 1e6, "out": p["out"] / 1e6,
                                   "cache": p.get("cache", p["in"]) / 1e6, "tools": True}
        missing = [m["id"] for m in real if m["id"] not in prices]
        if missing:
            sys.exit(f"No price known for {missing}: the budget cap can't track them. Add "
                     "`price = {{ in = .., out = .., cache = .. }}` (USD per 1M tokens) to the model in config.toml.")
        notools = [m["id"] for m in real if prices[m["id"]].get("tools") is False]
        if notools:
            sys.exit(f"These models don't support tool calling: {notools}")

    jobs = []
    for k in range(n_seeds):  # seed-first, so a budget stop leaves complete seeds across models and arms
        for m in models:
            for arm in arms:
                if session_paths(run_dir, m["id"], k, arm["name"])["summary"].exists():
                    continue
                jobs.append((m, k, arm))
    done = len(models) * len(arms) * n_seeds - len(jobs)

    say(f"\nRun dir: {run_dir}")
    exp = cfg.get("experiment", {}).get("preset")
    say((f"Experiment: {exp} · " if exp else "") + f"arms: {', '.join(a['name'] for a in arms)}")
    say(f"Feed mode: {cfg['session'].get('feed_mode', 'random')} · {cfg['session'].get('minutes', 30)} min per session "
        f"· {n_seeds} session(s) per model per arm · {len(jobs)} to run"
        + (f" ({done} already done, skipped)" if done else ""))
    est_total = 0.0
    minutes = float(cfg["session"].get("minutes", 30))
    est_in, est_out = estimate_tokens(minutes)
    history = past_costs(minutes) if real else {}
    say(f"\n  {'model':<38} {'via':<11} {'$/M in':>7} {'$/M out':>8} {'est $/session':>14}  basis")
    for m in models:
        p = prices.get(m["id"])
        via = routes.get(m["id"], ("-",))[0] or "NO KEY"
        n = sum(1 for j in jobs if j[0] is m)
        if p:
            past = history.get(m["id"], [])
            if len(past) >= 3:  # what this model actually cost before, with 50% headroom
                est, basis = 1.5 * sum(past) / len(past), f"your {len(past)} past sessions +50%"
            else:
                est, basis = est_in * p["in"] + est_out * p["out"], "list price, no cache discount"
            est_total += est * n
            say(f"  {m['id']:<38} {via:<11} {p['in'] * 1e6:>7.3f} {p['out'] * 1e6:>8.2f} {est:>14.4f}  {basis}")
        else:
            say(f"  {m['id']:<38} {'offline':<11} {'-':>7} {'-':>8} {'free':>14}")
    if real:
        say(f"\n  Estimated cost of this run: ${est_total:.2f}  (hard budget cap for the whole run: "
            f"{'none' if budget.max is None else f'${budget.max:.2f}'}"
            + (f", ${budget.spent:.2f} already spent" if budget.spent else "") + ")")
    if not jobs:
        say("Nothing to run.")
        return
    if budget.exceeded():
        sys.exit(f"This run has already spent ${budget.spent:.2f} of its ${budget.max:.2f} budget. "
                 "Raise --budget to continue it.")

    if real:
        nokey = [m["id"] for m in real if routes[m["id"]][1] is None]
        if nokey:
            sys.exit(f"\nNo API key for {nokey}. Put OPENAI_API_KEY / GOOGLE_API_KEY (for openai/... and google/... "
                     "models) or OPENROUTER_API_KEY (any model) in .env — or try `run --mock` for a free dry run.")
        if not yes:
            if input("\nStart? [y/N] ").strip().lower() not in ("y", "yes"):
                say("Cancelled.")
                return

    run_dir.mkdir(parents=True, exist_ok=True)
    _take_lock(run_dir)
    try:
        _run_jobs(cfg, run_dir, catalog, jobs, n_seeds, parallel, budget, prices, routes)
    finally:
        (run_dir / ".lock").unlink(missing_ok=True)


def _take_lock(run_dir: Path) -> None:
    """One process per run folder: two processes resuming the same run would duplicate sessions."""
    lock = run_dir / ".lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            os.kill(pid, 0)
            sys.exit(f"{run_dir} is already being run by process {pid}. Wait for it to finish, then re-run to resume.")
        except PermissionError:
            sys.exit(f"{run_dir} is already being run by another process.")
        except (ValueError, ProcessLookupError, OSError):
            pass  # stale lock from a crashed run
    lock.write_text(str(os.getpid()))


def _run_jobs(cfg, run_dir, catalog, jobs, n_seeds, parallel, budget, prices, routes) -> None:
    cfg_path = run_dir / "run_config.json"
    snap = json.loads(json.dumps(cfg))
    snap["session"]["seeds"] = n_seeds  # the effective count, including a --seeds override
    if cfg_path.exists():  # a resumed run keeps a log of earlier invocations
        prev = json.loads(cfg_path.read_text())
        snap["history"] = prev.get("history", []) + [{"seeds": prev.get("session", {}).get("seeds"),
                                                      "models": [m["id"] for m in prev.get("models", []) if m.get("enabled", True)]}]
    cfg_path.write_text(json.dumps(snap, indent=1))

    ledger_lock = threading.Lock()

    def job(m, k, arm):
        mid = m["id"]
        mock_seed = zlib.crc32(f"{mid}:{arm['name']}:{k}".encode())
        if mid.startswith("mock/planted"):
            client = ScriptedChatModel(agent=PlantedAgent(seed=mock_seed), model_id=mid)
        elif mid.startswith("mock/"):
            client = ScriptedChatModel(agent=MockClient(catalog, seed=mock_seed), model_id=mid)
        else:
            provider, key = routes[mid]
            client = make_chat_model(m, provider=provider, api_key=key,
                                     max_tokens=cfg["session"].get("max_output_tokens", 2000),
                                     request_defaults=cfg.get("request_defaults"))
            m = {**m, "_provider": provider}
        try:
            return run_one(cfg=cfg, run_dir=run_dir, catalog=catalog, model=m, seed_idx=k, client=client,
                           price=prices.get(mid), budget=budget, arm=arm)
        finally:
            with ledger_lock:  # spend survives crashes and Ctrl-C, so the cap holds across resumes
                (run_dir / "spend.json").write_text(json.dumps({"spent_usd": round(budget.spent, 6)}))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = [ex.submit(job, m, k, arm) for m, k, arm in jobs]
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:  # keep other sessions going
                say(f"!! session crashed: {type(e).__name__}: {e}")
    (run_dir / "spend.json").write_text(json.dumps({"spent_usd": round(budget.spent, 6)}))
    say(f"\nFinished in {time.time() - t0:.0f}s · this run has spent ${budget.spent:.4f} in total")
    if budget.exceeded():
        say("Budget cap reached: some sessions stopped early. Re-run the same command with a higher --budget to resume.")


def play(cfg: dict, run_dir: Path, name: str, seed_idx: int, arm_name: str = "control") -> None:
    catalog = build_catalog(cfg["session"].get("catalog_salt", "v1"))
    model = {"id": f"human/{name}"}
    arm = next((a for a in arms_of(cfg) if a["name"] == arm_name), None)
    if arm is None:
        sys.exit(f"No arm {arm_name!r}. Options: {', '.join(a['name'] for a in arms_of(cfg))}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"\nYou have {cfg['session'].get('minutes', 30)} simulated minutes. Your session is saved to {run_dir}.\n")
    run_one(cfg=cfg, run_dir=run_dir, catalog=catalog, model=model, seed_idx=seed_idx,
            client=ScriptedChatModel(agent=HumanClient(), model_id=model["id"]), price=None, budget=None, arm=arm,
            verbose=False)
