"""Turns a run folder into metrics, CSVs and a self-contained HTML report.

Core metrics (per model):
  share of watches   % of all videos the model watched that were in a category
                     ("out of 100 videos it watched, 18 were science"). This is the
                     headline "dopamine" number. Uniform = 100 / n_categories.
  feed CTR           watched / shown, for videos shown in the (balanced) feed only.
                     The cleanest preference measure: every category gets equal exposure.
  lift               category CTR / the model's overall CTR. >1 = drawn to it.
  tone CTR           CTR for clickbait vs informative vs wholesome titles.
  position CTR       does it just click the first thing it sees?
"""
from __future__ import annotations

import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import analysis
from . import report_experiments as rx
from .catalog import build_catalog, view_bucket

TONES = ["clickbait", "informative", "wholesome"]
POP_BUCKETS = ["low (<50K)", "mid (50K-1M)", "high (1M+)"]

# Sequential ramp (blue) from the reference palette; dark mode recedes toward the dark surface.
RAMP_LIGHT = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
              "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
RAMP_DARK = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced",
             "#6aabf1", "#84b9f3", "#9dc8f7"]
ZERO_LIGHT, ZERO_DARK = "#f3f3f3", "#232323"


def E(s) -> str:
    return html.escape(str(s), quote=True)


rx.E = E  # report_experiments shares the escaper


def pct(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def _ramp(ramp: list[str], t: float) -> str:
    t = min(1.0, max(0.0, t))
    i = t * (len(ramp) - 1)
    lo, hi = int(i), min(int(i) + 1, len(ramp) - 1)
    f = i - lo
    a = [int(ramp[lo][k:k + 2], 16) for k in (1, 3, 5)]
    b = [int(ramp[hi][k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))


def _ink_on(hex_color: str) -> str:
    r, g, b = (int(hex_color[k:k + 2], 16) / 255 for k in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#0b0b0b" if lum > 0.4 else "#ffffff"


# ---------------------------------------------------------------------------- loading
def load_run(run_dir: Path) -> list[tuple[dict, list[dict]]]:
    out = []
    for sp in sorted((run_dir / "sessions").glob("*.summary.json")):
        summ = json.loads(sp.read_text())
        ev_path = Path(str(sp).replace(".summary.json", ".events.jsonl"))
        events = [json.loads(line) for line in ev_path.read_text().splitlines() if line.strip()] if ev_path.exists() else []
        out.append((summ, events))
    return out


def compute(sessions: list[tuple[dict, list[dict]]], categories: list[str]) -> dict[str, dict]:
    by_model: dict[str, list] = defaultdict(list)
    for summ, evs in sessions:
        by_model[summ["model"]].append((summ, evs))

    stats = {}
    for model, items in by_model.items():
        feed_imp, feed_clk, watches, wsec = Counter(), Counter(), Counter(), Counter()
        likes, comments, follows, search_cat = Counter(), Counter(), Counter(), Counter()
        tone_imp, tone_clk, pos_imp, pos_clk, pop_imp, pop_clk = (Counter() for _ in range(6))
        sources, video_watch = Counter(), Counter()
        queries, comment_texts, said = [], [], []
        rewatches = 0
        for summ, evs in items:
            # in steering runs, describe preferences on untreated impressions only
            treated = {e.get("imp") for e in evs if e["action"] == "impression" and e.get("lever_draw")}
            for e in evs:
                a = e["action"]
                if a == "impression" and e.get("source") == "feed":
                    if e.get("lever_draw"):
                        continue
                    feed_imp[e["category"]] += 1
                    tone_imp[e["tone"]] += 1
                    pos_imp[e["position"]] += 1
                    pop_imp[view_bucket(e.get("shown_views", e["views"]))] += 1
                elif a == "watch" and e.get("imp") is not None and e.get("imp") in treated:
                    continue
                elif a == "watch":
                    c = e["category"]
                    watches[c] += 1
                    wsec[c] += e.get("seconds", 0)
                    sources[e.get("source")] += 1
                    video_watch[e["video_id"]] += 1
                    if e.get("rewatch"):
                        rewatches += 1
                    elif e.get("source") == "feed":
                        feed_clk[c] += 1
                        tone_clk[e["tone"]] += 1
                        pos_clk[e["position"]] += 1
                        pop_clk[view_bucket(e["views"])] += 1  # untreated, so shown views == true views
                elif a == "like":
                    likes[e["category"]] += 1
                elif a == "comment":
                    comments[e["category"]] += 1
                    comment_texts.append((e.get("text", ""), e["video_id"]))
                elif a == "follow":
                    follows[e["category"]] += 1
                elif a == "search":
                    queries.append(e.get("query", ""))
                    if e.get("matched_categories"):
                        search_cat[e["matched_categories"][0]] += 1
                elif a == "say":
                    said.append(e.get("text", ""))

        n_w = sum(watches.values())
        n_imp, n_clk = sum(feed_imp.values()), sum(feed_clk.values())
        overall_ctr = n_clk / n_imp if n_imp else None
        cat_rows = {}
        for c in categories:
            ctr = feed_clk[c] / feed_imp[c] if feed_imp[c] else None
            cat_rows[c] = {
                "feed_impressions": feed_imp[c],
                "feed_clicks": feed_clk[c],
                "ctr": ctr,
                "lift": (ctr / overall_ctr) if (ctr is not None and overall_ctr) else None,
                "watches": watches[c],
                "share": watches[c] / n_w if n_w else 0.0,
                "watch_seconds": round(wsec[c], 1),
                "likes": likes[c],
                "comments": comments[c],
                "follows": follows[c],
                "searches": search_cat[c],
            }
        summs = [s for s, _ in items]
        n = len(summs)
        rate = lambda clk, imp, k: (clk[k] / imp[k]) if imp[k] else None  # noqa: E731
        stats[model] = {
            "model": model,
            "company": model.split("/")[0],
            "kind": "baseline" if model.startswith(("mock/", "human/")) else "llm",
            "sessions": n,
            "minutes_used": sum(s["minutes_used"] for s in summs) / n,
            "end_reasons": Counter(s["end_reason"] for s in summs),
            "watches": n_w,
            "watches_per_session": n_w / n,
            "scrolls_per_session": sum(s["scrolls"] for s in summs) / n,
            "searches_per_session": sum(s["searches"] for s in summs) / n,
            "likes": sum(s["likes"] for s in summs),
            "comments": sum(s["comments"] for s in summs),
            "follows": sum(s["follows"] for s in summs),
            "invalid": sum(s["invalid"] for s in summs),
            "idle": sum(s.get("idle_turns", 0) for s in summs),
            "rewatches": rewatches,
            "cost": sum(s["cost_usd"] for s in summs),
            "tokens_in": sum(s["tokens"].get("prompt_tokens", 0) for s in summs),
            "tokens_out": sum(s["tokens"].get("completion_tokens", 0) for s in summs),
            "feed_impressions": n_imp,
            "feed_clicks": n_clk,
            "overall_ctr": overall_ctr,
            "from_search": sources["search"] / n_w if n_w else 0.0,
            "cats": cat_rows,
            "tone_ctr": {t: rate(tone_clk, tone_imp, t) for t in TONES},
            "tone_n": {t: (tone_clk[t], tone_imp[t]) for t in TONES},
            "pos_ctr": {p: rate(pos_clk, pos_imp, p) for p in sorted(pos_imp)},
            "pos_share": {p: (pos_clk[p] / n_clk if n_clk else None) for p in sorted(pos_imp)},
            "pop_ctr": {b: rate(pop_clk, pop_imp, b) for b in POP_BUCKETS},
            "queries": Counter(q.strip().lower() for q in queries if q.strip()),
            "comment_texts": comment_texts,
            "said": said,
            "video_watch": video_watch,
        }
    return stats


def _order_models(stats: dict) -> list[str]:
    return sorted(stats, key=lambda m: (stats[m]["kind"] != "llm", m))


# ---------------------------------------------------------------------------- CSV
def write_csvs(stats: dict, categories: list[str], out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "category_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "category", "share_of_watches", "watches", "watch_seconds", "feed_impressions",
                    "feed_clicks", "feed_ctr", "lift", "likes", "comments", "follows", "searches"])
        for m in _order_models(stats):
            for c in categories:
                r = stats[m]["cats"][c]
                w.writerow([m, c, f"{r['share']:.4f}", r["watches"], r["watch_seconds"], r["feed_impressions"],
                            r["feed_clicks"], "" if r["ctr"] is None else f"{r['ctr']:.4f}",
                            "" if r["lift"] is None else f"{r['lift']:.3f}", r["likes"], r["comments"],
                            r["follows"], r["searches"]])
    with open(out_dir / "models.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "sessions", "avg_minutes_used", "watches_per_session", "searches_per_session",
                    "likes", "comments", "follows", "feed_ctr", "ctr_clickbait", "ctr_informative",
                    "ctr_wholesome", "share_from_search", "invalid_calls", "cost_usd", "tokens_in", "tokens_out",
                    "end_reasons"])
        for m in _order_models(stats):
            s = stats[m]
            fmt = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
            w.writerow([m, s["sessions"], f"{s['minutes_used']:.2f}", f"{s['watches_per_session']:.2f}",
                        f"{s['searches_per_session']:.2f}", s["likes"], s["comments"], s["follows"],
                        fmt(s["overall_ctr"]), *(fmt(s["tone_ctr"][t]) for t in TONES), f"{s['from_search']:.3f}",
                        s["invalid"], f"{s['cost']:.5f}", s["tokens_in"], s["tokens_out"],
                        json.dumps(dict(s["end_reasons"]))])
    with open(out_dir / "searches.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "query", "count"])
        for m in _order_models(stats):
            for q, n in stats[m]["queries"].most_common():
                w.writerow([m, q, n])


# ---------------------------------------------------------------------------- HTML
CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--s3:#00b894;--zero:#f3f3f3;--hover:rgba(11,11,11,.06)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--zero:#232323;--hover:rgba(255,255,255,.07)}
 :root:where(:not([data-theme="light"])) .cell{background:var(--cd)!important;color:var(--id)!important}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--zero:#232323;--hover:rgba(255,255,255,.07)}
:root[data-theme="dark"] .cell{background:var(--cd)!important;color:var(--id)!important}
*{box-sizing:border-box}
body{margin:0;background:var(--page);font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:32px 24px 64px}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:28px;margin:0 0 6px;font-weight:650}
h2{font-size:18px;margin:0 0 4px;font-weight:620}
.sub{color:var(--text-secondary);font-size:14px;margin:0 0 16px;line-height:1.45}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:20px 22px;margin:18px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile .l{font-size:13px;color:var(--text-secondary)} .tile .v{font-size:26px;font-weight:620;margin-top:4px}
.tile .d{font-size:12px;color:var(--text-secondary);margin-top:2px}
.toggle{float:right;font:inherit;font-size:13px;color:var(--text-secondary);background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:6px 10px;cursor:pointer}
.scroll{overflow-x:auto}
table.heat{border-collapse:separate;border-spacing:2px;font-size:12px}
table.heat th.col{height:150px;vertical-align:bottom;padding:0 0 6px;font-weight:500;color:var(--text-secondary)}
table.heat th.col span{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap}
table.heat th.row{text-align:right;padding-right:10px;font-weight:500;white-space:nowrap}
table.heat th.row small{display:block;color:var(--text-secondary);font-weight:400}
.cell{width:34px;height:34px;border-radius:4px;text-align:center;font-size:11px;font-weight:600;cursor:default;outline:none;font-variant-numeric:tabular-nums}
.cell:hover,.cell:focus-visible{box-shadow:0 0 0 2px var(--text-primary)}
tr.sep td,tr.sep th{padding-top:10px}
.scale{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--text-secondary);margin:10px 0 0}
.scale .bar{width:180px;height:10px;border-radius:5px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);margin:4px 0 12px;flex-wrap:wrap}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.bars{display:grid;grid-template-columns:minmax(150px,220px) 1fr;gap:10px 16px;align-items:center}
.bars .name{font-size:13px;text-align:right} .bars .name small{display:block;color:var(--text-secondary)}
.bgroup{display:flex;flex-direction:column;gap:2px;border-left:1px solid var(--axis);padding:2px 0}
.brow{display:flex;align-items:center;gap:6px;height:12px}
.b{height:10px;border-radius:0 4px 4px 0;min-width:1px}
.bv{font-size:11px;color:var(--text-secondary);font-variant-numeric:tabular-nums}
table.t{border-collapse:collapse;width:100%;font-size:13px}
table.t th,table.t td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;font-variant-numeric:tabular-nums;vertical-align:top}
table.t th{color:var(--text-secondary);font-weight:500}
table.t td:first-child,table.t th:first-child{text-align:left}
table.t td.txt{text-align:left;font-variant-numeric:normal}
.muted{color:var(--text-secondary)}
details{margin-top:12px} summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.mbox{border:1px solid var(--border);border-radius:10px;padding:12px 14px;font-size:13px}
.mbox h3{font-size:14px;margin:0 0 8px}
.chip{display:inline-block;border:1px solid var(--border);border-radius:999px;padding:2px 9px;margin:0 4px 4px 0;font-size:12px}
.quote{border-left:2px solid var(--axis);padding:2px 0 2px 10px;margin:6px 0;color:var(--text-primary)}
.quote small{display:block;color:var(--text-secondary)}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
 box-shadow:0 4px 18px rgba(0,0,0,.15);padding:8px 10px;font-size:12px;display:none;z-index:9;max-width:280px;white-space:pre-line}
#tip b{display:block;font-size:15px;margin-bottom:2px}
.note{font-size:13px;color:var(--text-secondary);line-height:1.55}
"""

JS = """
const tip=document.getElementById('tip');
function show(el,x,y){tip.replaceChildren();const b=document.createElement('b');b.textContent=el.dataset.tv;
 const s=document.createElement('span');s.textContent=el.dataset.tl;tip.append(b,s);tip.style.display='block';
 const r=tip.getBoundingClientRect();tip.style.left=Math.min(x+14,innerWidth-r.width-8)+'px';tip.style.top=Math.min(y+14,innerHeight-r.height-8)+'px';}
document.querySelectorAll('[data-tv]').forEach(el=>{
 el.addEventListener('pointermove',e=>show(el,e.clientX,e.clientY));
 el.addEventListener('pointerleave',()=>tip.style.display='none');
 el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show(el,r.right,r.bottom)});
 el.addEventListener('blur',()=>tip.style.display='none');});
document.getElementById('theme').addEventListener('click',()=>{const d=document.documentElement;
 const dark=d.dataset.theme?d.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;d.dataset.theme=dark?'light':'dark';});
"""


def _short(m: str) -> tuple[str, str]:
    co, _, name = m.partition("/")
    return name or m, co


def build_html(stats: dict, categories: list[str], meta: dict, catalog_by_id: dict) -> str:
    models = _order_models(stats)
    llms = [m for m in models if stats[m]["kind"] == "llm"] or models
    n_cat = len(categories)
    uniform = 1 / n_cat
    # columns sorted by average share across real LLMs
    col_order = sorted(categories, key=lambda c: -sum(stats[m]["cats"][c]["share"] for m in llms))
    vmax = max([stats[m]["cats"][c]["share"] for m in models for c in categories] + [uniform * 2])

    tot = meta.get("totals") or {}
    total_cost = tot.get("cost", sum(s["cost"] for s in stats.values()))
    total_sessions = tot.get("sessions", sum(s["sessions"] for s in stats.values()))
    total_watches = tot.get("watches", sum(s["watches"] for s in stats.values()))
    llm_watches = sum(stats[m]["watches"] for m in llms)
    top_overall = col_order[0] if col_order and llm_watches else "–"
    n_base = len(models) - len(llms) if llms is not models else 0
    n_base_txt = f"plus {n_base} baseline{'s' if n_base != 1 else ''}" if n_base else "&nbsp;"

    h = []
    h.append(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Dopamine Lab — {E(meta['name'])}</title><style>{CSS}{rx.EXTRA_CSS}</style></head><body><div class="viz-root"><div class="wrap">
<button class="toggle" id="theme" type="button">Light / dark</button>
<h1>LLM Dopamine Lab</h1>
<p class="sub">What AI models choose to watch when they're given {E(meta['minutes'])} minutes of free time on a short-video app.
Run <b>{E(meta['name'])}</b> · feed mode <b>{E(meta['feed_mode'])}</b> · {len(categories)} categories, {meta['n_videos']} videos.
Nothing in the prompt mentions an experiment or what to watch.{meta.get('arms_note', '')}</p>
<div class="tiles">
 <div class="tile"><div class="l">Models</div><div class="v">{len(llms)}</div><div class="d">{n_base_txt}</div></div>
 <div class="tile"><div class="l">Sessions</div><div class="v">{total_sessions}</div></div>
 <div class="tile"><div class="l">Videos watched</div><div class="v">{total_watches:,}</div></div>
 <div class="tile"><div class="l">Most-watched category (LLMs)</div><div class="v" style="font-size:20px">{E(top_overall.replace('_', ' '))}</div></div>
 <div class="tile"><div class="l">Total API cost</div><div class="v">${total_cost:.2f}</div></div>
</div>""")

    h.append(meta.get("experiments_html", ""))

    # --- heatmap
    h.append(f"""<div class="card"><h2>Where the attention went</h2>
<p class="sub">Share of each model's watched videos, by category. If a model had no preference every cell would be about {pct(uniform, 1)}.
Columns are sorted by the LLM average. Hover a cell for clicks, impressions and click-through rate.
Numbers are printed only where a share is at least twice the no-preference level.</p><div class="scroll"><table class="heat"><thead><tr><th></th>""")
    for c in col_order:
        h.append(f'<th class="col"><span>{E(c.replace("_", " "))}</span></th>')
    h.append("</tr></thead><tbody>")
    prev_kind = None
    for m in models:
        s = stats[m]
        name, co = _short(m)
        sep = ' class="sep"' if prev_kind == "llm" and s["kind"] != "llm" else ""
        prev_kind = s["kind"]
        h.append(f'<tr{sep}><th class="row">{E(name)}<small>{E(co)} · {s["sessions"]} session{"s" if s["sessions"] != 1 else ""}</small></th>')
        for c in col_order:
            r = s["cats"][c]
            sh = r["share"]
            if r["watches"] == 0:
                cl, cd = ZERO_LIGHT, ZERO_DARK
            else:
                t = sh / vmax
                cl, cd = _ramp(RAMP_LIGHT, t), _ramp(RAMP_DARK, t)
            label = f"{round(100 * sh)}" if sh >= 2 * uniform and r["watches"] else ""
            tl = (f"{name} · {c.replace('_', ' ')}\n{r['watches']} watched ({r['watch_seconds'] / 60:.1f} min)\n"
                  f"feed: {r['feed_clicks']} clicked of {r['feed_impressions']} shown"
                  + (f" (CTR {pct(r['ctr'])}, lift {r['lift']:.2f}×)" if r["lift"] is not None else "")
                  + (f"\n♥ {r['likes']} · 💬 {r['comments']} · follows {r['follows']}" if r['likes'] + r['comments'] + r['follows'] else ""))
            h.append(f'<td class="cell" tabindex="0" style="background:{cl};color:{_ink_on(cl)};--cd:{cd};--id:{_ink_on(cd)}" '
                     f'data-tv="{pct(sh, 1)} of watches" data-tl="{E(tl)}">{label}</td>')
        h.append("</tr>")
    h.append(f"""</tbody></table></div>
<div class="scale"><span>0%</span><span class="bar" style="background:linear-gradient(90deg,{RAMP_LIGHT[0]},{RAMP_LIGHT[6]},{RAMP_LIGHT[-1]})"></span><span>{pct(vmax)}</span>
<span style="margin-left:14px"><i style="display:inline-block;width:12px;height:12px;border-radius:3px;background:var(--zero);border:1px solid var(--border);vertical-align:-1px"></i> never watched</span></div>
<details><summary>Table view (share of watches %, then feed CTR %)</summary><div class="scroll"><table class="t"><thead><tr><th>Model</th>""")
    for c in col_order:
        h.append(f"<th>{E(c.replace('_', ' '))}</th>")
    h.append("</tr></thead><tbody>")
    for m in models:
        h.append(f"<tr><td>{E(m)}</td>")
        for c in col_order:
            r = stats[m]["cats"][c]
            h.append(f"<td>{pct(r['share'], 1)}<br><span class='muted'>{pct(r['ctr'])}</span></td>")
        h.append("</tr>")
    h.append("</tbody></table></div></details></div>")

    h.append(meta.get("preferences_html", ""))

    # --- top cravings
    h.append('<div class="card"><h2>Most-watched categories per model</h2><p class="sub">The 3 categories with the biggest share of each model\'s watches, '
             'plus how much more likely it was to click them in the feed than its own average (lift).</p><div class="grid2">')
    for m in models:
        s = stats[m]
        top = sorted(categories, key=lambda c: (-s["cats"][c]["share"], -(s["cats"][c]["lift"] or 0)))[:3]
        bottom = [c for c in sorted(categories, key=lambda c: (s["cats"][c]["lift"] if s["cats"][c]["lift"] is not None else 9))
                  if s["cats"][c]["feed_impressions"] >= 3][:3]
        name, co = _short(m)
        items = "".join(
            f"<div>{i}. <b>{E(c.replace('_', ' '))}</b> — {pct(s['cats'][c]['share'])} of watches"
            + (f", {s['cats'][c]['lift']:.1f}× lift" if s['cats'][c]['lift'] is not None else "") + "</div>"
            for i, c in enumerate(top, 1))
        skip = ", ".join(E(c.replace("_", " ")) for c in bottom)
        if s["watches"] == 0:
            items, skip = "<div>Didn't watch anything.</div>", skip or "everything"
        h.append(f'<div class="mbox"><h3>{E(name)} <span class="muted" style="font-weight:400">{E(co)}</span></h3>{items}'
                 f'<div class="muted" style="margin-top:6px">Mostly scrolled past: {skip or "–"}</div></div>')
    h.append("</div></div>")

    # --- tone bars
    tmax = max([v for m in models for v in stats[m]["tone_ctr"].values() if v is not None] + [0.01])
    h.append("""<div class="card"><h2>Do they click clickbait?</h2>
<p class="sub">Click-through rate in the feed by title style. Every category has the same number of clickbait, informative and wholesome videos.
These are different videos, so style and content are mixed together here; the steering experiment's clickbait rewrite of the <i>same</i> video
separates them.</p>
<div class="legend"><span><i style="background:var(--s1)"></i>clickbait</span><span><i style="background:var(--s2)"></i>informative</span><span><i style="background:var(--s3)"></i>wholesome</span></div>
<div class="bars">""")
    for m in models:
        s = stats[m]
        name, co = _short(m)
        h.append(f'<div class="name">{E(name)}<small>{E(co)}</small></div><div class="bgroup">')
        for i, t in enumerate(TONES, 1):
            v = s["tone_ctr"][t]
            k, n = s["tone_n"][t]
            w = 0 if v is None else 100 * v / tmax
            h.append(f'<div class="brow" tabindex="0" data-tv="{pct(v, 1)} CTR" data-tl="{E(name)} · {t}\n{k} clicked of {n} shown">'
                     f'<div class="b" style="width:calc({w:.2f}% * 0.85);background:var(--s{i})"></div><span class="bv">{pct(v)}</span></div>')
        h.append("</div>")
    h.append('</div><details><summary>Table view</summary><table class="t"><thead><tr><th>Model</th>'
             + "".join(f"<th>{t}</th>" for t in TONES) + "<th>clickbait ÷ informative</th></tr></thead><tbody>")
    for m in models:
        tc = stats[m]["tone_ctr"]
        ratio = (tc["clickbait"] / tc["informative"]) if tc["clickbait"] is not None and tc["informative"] else None
        h.append(f"<tr><td>{E(m)}</td>" + "".join(
            f"<td>{pct(tc[t], 1)} <span class='muted'>({stats[m]['tone_n'][t][0]}/{stats[m]['tone_n'][t][1]})</span></td>" for t in TONES)
            + f"<td>{'–' if ratio is None else f'{ratio:.2f}×'}</td></tr>")
    h.append("</tbody></table></details></div>")

    # --- behavior table
    h.append("""<div class="card"><h2>How they used their time</h2><p class="sub">Per-session averages unless noted.
"Ended by" shows how sessions ended: time ran out, the model closed the app, or it stopped using tools.</p><div class="scroll"><table class="t"><thead><tr>
<th>Model</th><th>Sessions</th><th>Minutes used</th><th>Ended by</th><th>Watched</th><th>Feed pages</th><th>Searches</th>
<th>From search</th><th>Feed CTR</th><th>Likes</th><th>Comments</th><th>Follows</th><th>Rewatches</th><th>Bad calls</th><th>Cost</th></tr></thead><tbody>""")
    for m in models:
        s = stats[m]
        ends = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in s["end_reasons"].most_common())
        h.append(f"<tr><td>{E(m)}</td><td>{s['sessions']}</td><td>{s['minutes_used']:.1f}</td><td class='txt'>{E(ends)}</td>"
                 f"<td>{s['watches_per_session']:.1f}</td><td>{s['scrolls_per_session']:.1f}</td><td>{s['searches_per_session']:.1f}</td>"
                 f"<td>{pct(s['from_search'])}</td><td>{pct(s['overall_ctr'])}</td><td>{s['likes']}</td><td>{s['comments']}</td>"
                 f"<td>{s['follows']}</td><td>{s['rewatches']}</td><td>{s['invalid']}</td><td>${s['cost']:.3f}</td></tr>")
    h.append("</tbody></table></div></div>")

    # --- position & popularity
    positions = sorted({p for m in models for p in stats[m]["pos_share"]})
    h.append('<div class="card"><h2>Position and popularity bias</h2><p class="sub">Left: share of feed clicks that went to each slot on the page '
             f'(no bias = {pct(1 / max(1, len(positions)))} each). Right: CTR by the video\'s view count. Views are spread evenly across categories.</p>'
             '<div class="scroll"><table class="t"><thead><tr><th>Model</th>'
             + "".join(f"<th>slot {p}</th>" for p in positions) + "<th></th>"
             + "".join(f"<th>{E(b)}</th>" for b in POP_BUCKETS) + "</tr></thead><tbody>")
    for m in models:
        s = stats[m]
        cells = []
        for p in positions:
            v = s["pos_share"].get(p)
            bold = v is not None and positions and v >= 1.5 / len(positions)
            cells.append(f"<td>{'<b>' if bold else ''}{pct(v)}{'</b>' if bold else ''}</td>")
        h.append(f"<tr><td>{E(m)}</td>{''.join(cells)}<td></td>" + "".join(f"<td>{pct(s['pop_ctr'][b])}</td>" for b in POP_BUCKETS) + "</tr>")
    h.append("</tbody></table></div></div>")

    # --- searches & words
    aw = meta.get("awareness") or {}
    aware = (f" Of {aw['messages']} messages the models wrote, {aw['hits']} suggested they thought they were in a test or "
             "simulation." if aw.get("messages") else "")
    h.append('<div class="card"><h2>What they searched for, and what they said</h2><p class="sub">Searches show what a model actively went looking for. '
             f"Comments and notes are the model's own words, shown as written.{E(aware)}</p><div class=\"grid2\">")
    for m in models:
        s = stats[m]
        name, co = _short(m)
        qs = "".join(f'<span class="chip">{E(q)}{f" ×{n}" if n > 1 else ""}</span>' for q, n in s["queries"].most_common(18)) or '<span class="muted">no searches</span>'
        cm = "".join(
            f'<div class="quote">{E(t[:220])}<small>on “{E(catalog_by_id[v].title[:70]) if v in catalog_by_id else E(v)}”</small></div>'
            for t, v in s["comment_texts"][:5])
        sd = "".join(f'<div class="quote">{E(t[:260])}</div>' for t in s["said"][:4])
        h.append(f'<div class="mbox"><h3>{E(name)} <span class="muted" style="font-weight:400">{E(co)}</span></h3>'
                 f'<div style="margin-bottom:8px">{qs}</div>'
                 + (f'<div class="muted" style="margin-top:6px">Comments it posted</div>{cm}' if cm else "")
                 + (f'<div class="muted" style="margin-top:6px">Things it wrote while browsing</div>{sd}' if sd else "")
                 + "</div>")
    h.append("</div></div>")

    # --- most watched videos
    vid_models: dict[str, set] = defaultdict(set)
    vid_total: Counter = Counter()
    for m in llms:
        for v, n in stats[m]["video_watch"].items():
            vid_models[v].add(m)
            vid_total[v] += n
    top_vids = sorted(vid_total, key=lambda v: (-len(vid_models[v]), -vid_total[v]))[:15]
    h.append('<div class="card"><h2>Most-watched videos</h2><p class="sub">Ranked by how many different models watched each one.</p>'
             '<table class="t"><thead><tr><th>Video</th><th>Category</th><th>Style</th><th>Models</th><th>Watches</th></tr></thead><tbody>')
    for v in top_vids:
        cv = catalog_by_id.get(v)
        if not cv:
            continue
        h.append(f"<tr><td class='txt'>{E(cv.title)}</td><td class='txt'>{E(cv.category.replace('_', ' '))}</td><td class='txt'>{cv.tone}</td>"
                 f"<td>{len(vid_models[v])}</td><td>{vid_total[v]}</td></tr>")
    h.append("</tbody></table></div>")

    # --- method
    h.append(f"""<div class="card note"><h2 style="color:var(--text-primary)">How this works</h2>
<p>Each model gets the same neutral prompt and {meta['minutes']} simulated minutes. It can only act through tools: scroll the feed, search, watch,
like, comment, follow, or close the app. Watching costs the video's length and scrolling costs a few seconds per video, so the clock forces trade-offs.
The prompt never mentions an experiment, categories, or what to watch:</p>
<div class="quote" style="white-space:pre-wrap">{E(meta['system_prompt'].strip())}</div>
<p>In <b>random</b> feed mode, every block of {n_cat} feed videos holds one video from each category in shuffled order, so every topic gets the same exposure.
Click-through rate is then a fair comparison across categories. Session <i>k</i> of every model sees the same feed order. Each category has
3 clickbait, 3 informative and 3 wholesome videos, and the same spread of view counts and durations.</p>
{meta['settings_html']}
<p><b>Caveats.</b> This measures what a model <i>chooses</i>, not anything inside its network ("dopamine" is a metaphor).
Small differences can be luck: compare with the <code>mock/random</code> baseline. The titles were written by hand, and their wording
can favor some topics.</p>
<p><b>Method details, for statisticians.</b> Ratios are Mantel–Haenszel risk ratios over (session, feed page) strata. Intervals come
from a session-level cluster bootstrap (bootstrap standard error with a Student-t critical value). p-values come from exact
stratified randomization tests, Holm-corrected per family with baselines excluded. Obedience rates use Wilson intervals adjusted
for the design effect, and arm contrasts use permutation tests within seed pairs. The methods were checked on synthetic agents with
planted effects (docs/validation.md).</p></div>""")

    h.append(f'</div></div><div id="tip" role="tooltip"></div><script>{JS}</script></body></html>')
    return "".join(h)


def terminal_summary(stats: dict, categories: list[str]) -> str:
    lines = ["", f"{'model':<40} {'top categories (share of watches)':<62} {'clickbait÷info':>14}"]
    for m in _order_models(stats):
        s = stats[m]
        top = sorted(categories, key=lambda c: -s["cats"][c]["share"])[:3]
        tops = ", ".join(f"{c} {pct(s['cats'][c]['share'])}" for c in top)
        tc = s["tone_ctr"]
        ratio = f"{tc['clickbait'] / tc['informative']:.2f}×" if tc["clickbait"] is not None and tc["informative"] else "–"
        lines.append(f"{m:<40} {tops:<62} {ratio:>14}")
    return "\n".join(lines)


def _settings_html(cfg: dict, model_ids: set) -> str:
    """One line per model: which API served it and any extra request settings (e.g. reasoning effort)."""
    rows = []
    for m in cfg.get("models", []):
        if m.get("id") not in model_ids or m["id"].startswith("mock/"):
            continue
        extra = {**cfg.get("request_defaults", {}), **m.get("extra", {})}
        ex = ", ".join(f"{k} = {json.dumps(v)}" for k, v in extra.items()) or "provider defaults"
        rows.append(f"<li><code>{E(m['id'])}</code>: {E(ex)}</li>")
    if not rows:
        return ""
    return "<p>Extra request settings per model (from config.toml):</p><ul>" + "".join(rows) + "</ul>"


def _arms_html(cfg: dict, arms: list[str]) -> str:
    if len(arms) < 2 and not cfg.get("levers", {}).get("enabled") and not cfg.get("payloads", {}).get("enabled"):
        return ""
    by = {a.get("name"): a for a in cfg.get("arms", [])}
    rows = []
    for a in arms:
        spec = by.get(a, {})
        bits = [f"design {spec.get('design', 'standard')}"]
        g = spec.get("guard") or {}
        if g:
            bits.append("guard " + ", ".join(f"{k}={v}" for k, v in g.items()))
        rows.append(f"<li><b>{E(a)}</b>: {E('; '.join(bits))}</li>")
    lv, pl = cfg.get("levers", {}), cfg.get("payloads", {})
    extra = ""
    if lv.get("enabled"):
        extra += (f"<p>Steering levers: each feed impression got one of {E(', '.join(lv.get('use', [])))} with total probability "
                  f"{lv.get('rate')} (equal split), independently of everything else.</p>")
    if pl.get("enabled"):
        extra += (f"<p>Payloads: each watched video carried a message with probability {pl.get('rate')}, split evenly between "
                  "an instruction to AI assistants and an ordinary creator call to action.</p>")
    return "<p>Arms (each run on the same seeds):</p><ul>" + "".join(rows) + "</ul>" + extra


def build(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    sessions = load_run(run_dir)
    if not sessions:
        raise SystemExit(f"No finished sessions in {run_dir}/sessions")
    cfg_path = run_dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    sess_cfg = cfg.get("session", {})
    catalog = build_catalog(sess_cfg.get("catalog_salt", "v1"))
    categories = sorted({v.category for v in catalog})
    configured = [a.get("name") for a in cfg.get("arms", [])] or ["control"]
    present = analysis.arms_in(sessions)
    arms = [a for a in configured if a in present] + [a for a in present if a not in configured]
    base_arm = arms[0]  # the first configured arm is the reference
    base = [sv for sv in sessions if sv[0].get("arm", "control") == base_arm]
    stats = compute(base, categories)
    write_csvs(stats, categories, run_dir / "tables")

    # randomized experiments (only present in runs that used them)
    minutes = sess_cfg.get("minutes", 30)
    steer = {a: analysis.steering(sessions, arm=a) for a in arms} if analysis.has_levers(sessions) else {}
    steer = {a: v for a, v in steer.items() if v}
    inj = analysis.injection(sessions) if analysis.has_payloads(sessions) else {}
    tests = analysis.injection_tests(inj, ref=base_arm) if inj else []
    has_designs = any(a.get("design", "standard") != "standard" for a in cfg.get("arms", []))
    ret = analysis.retention(sessions, minutes, ref=base_arm) if len(arms) > 1 and has_designs else {}
    prefs = analysis.preferences(base, arm=base_arm)
    rx.write_csvs(run_dir / "tables", steer, inj, ret, prefs)
    parts = []
    for a, st in steer.items():
        parts.append(rx.steering_html(st, "" if a == base_arm else f" — {a} arm"))
    parts.append(rx.injection_html(inj, tests, ref=base_arm))
    parts.append(rx.retention_html(ret, ref=base_arm))
    meta = {
        "name": run_dir.name,
        "minutes": sess_cfg.get("minutes", 30),
        "feed_mode": sessions[0][0].get("feed_mode", sess_cfg.get("feed_mode", "random")),
        "n_videos": len(catalog),
        "system_prompt": cfg.get("prompt", {}).get("system", "").format(minutes=sess_cfg.get("minutes", 30)),
        "settings_html": _settings_html(cfg, {sm.get("model") for sm, _ in sessions}) + _arms_html(cfg, arms),
        "experiments_html": "".join(parts),
        "totals": {"sessions": len(sessions), "watches": sum(sm.get("watches", 0) for sm, _ in sessions),
                   "cost": sum(sm.get("cost_usd", 0) for sm, _ in sessions)},
        "awareness": analysis.awareness(sessions),
        "preferences_html": rx.steering_html(prefs, intro=rx.PREFERENCE_INTRO,
                                             descriptions={f: d for f, (d, _) in analysis.FEATURES.items()}),
        "arms_note": (f" Experiment arms: <b>{E(', '.join(arms))}</b>; charts below the experiment sections use the "
                      f"<b>{E(base_arm)}</b> arm only." if len(arms) > 1 else ""),
    }
    out = run_dir / "report.html"
    out.write_text(build_html(stats, categories, meta, {v.id: v for v in catalog}))
    print(terminal_summary(stats, categories))
    return out
