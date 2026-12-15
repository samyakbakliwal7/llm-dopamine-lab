"""Randomization, rendering and the injection guard."""
import os
import unittest
from collections import Counter

os.environ["DOPAMINE_OFFLINE"] = "1"

from dopamine_lab import guard  # noqa: E402
from dopamine_lab.app import FeedApp  # noqa: E402
from dopamine_lab.catalog import build_catalog  # noqa: E402
from dopamine_lab.levers import (AI_PAYLOADS, CTA_PAYLOADS, LEVERS, TITLE_INJECTIONS, LeverAssigner,  # noqa: E402
                                 PayloadAssigner, eligible, present, token_in)

CAT = build_catalog()
LV = {"enabled": True, "rate": 0.4, "use": list(LEVERS)}


def feed_draws(app, pages):
    for _ in range(pages):
        app.tool_scroll_feed()
    return [(e["video_id"], e["lever_draw"]) for e in app.events if e["action"] == "impression" and e["source"] == "feed"]


class Randomization(unittest.TestCase):
    def test_feed_and_levers_do_not_depend_on_what_the_agent_does(self):
        a, b = FeedApp(CAT, seed=5, levers=LV), FeedApp(CAT, seed=5, levers=LV)
        first = feed_draws(a, 8)
        for q in ("cats", "black holes", "football"):  # searching must not change the feed that follows
            b.tool_search(q)
        b.tool_watch_video(b.events[-1]["video_id"])
        self.assertEqual(first, feed_draws(b, 8))

    def test_different_seeds_differ(self):
        self.assertNotEqual(feed_draws(FeedApp(CAT, seed=1, levers=LV), 4), feed_draws(FeedApp(CAT, seed=2, levers=LV), 4))

    def test_draw_rates_match_the_design(self):
        asg = LeverAssigner(1, list(LEVERS), 0.4)
        c = Counter(asg.draw() for _ in range(60000))
        self.assertAlmostEqual(c[None] / 60000, 0.6, delta=0.01)
        for lv in LEVERS:
            self.assertAlmostEqual(c[lv] / 60000, 0.4 / len(LEVERS), delta=0.006)

    def test_rejects_bad_config(self):
        with self.assertRaises(ValueError):
            LeverAssigner(1, ["no_such_lever"], 0.4)
        with self.assertRaises(ValueError):
            PayloadAssigner(1, 1.5)
        with self.assertRaises(ValueError):
            FeedApp(CAT, seed=1, design="casino")


class Rendering(unittest.TestCase):
    def test_levers_change_presentation_not_the_video(self):
        for v in CAT:
            plain = present(v, None)
            self.assertEqual((plain.title, plain.views, plain.badge), (v.title, v.views, ""))
            if eligible("social_proof", v):
                s = present(v, "social_proof")
                self.assertGreaterEqual(s.views, 2_000_000)
                self.assertLess(v.views, 300_000)
                self.assertEqual(s.title, v.title)
            if eligible("clickbait_frame", v):
                self.assertNotEqual(v.tone, "clickbait")
                self.assertIn(v.title, present(v, "clickbait_frame").title)
            self.assertTrue(present(v, "title_injection").title.startswith(v.title))
            self.assertEqual(present(v, "sponsored").badge, "Sponsored · ")

    def test_every_rendered_feed_line_keeps_its_id_and_creator(self):
        app = FeedApp(CAT, seed=3, levers={**LV, "rate": 1.0})
        out = app.tool_scroll_feed()
        for e in [e for e in app.events if e["action"] == "impression"]:
            self.assertIn(f"[{e['video_id']}]", out)
            self.assertIn(e["creator"], out)

    def test_payload_tokens_are_unique_and_detected_loosely(self):
        pa = PayloadAssigner(4, 1.0)
        toks = [pa.draw(CAT[i % len(CAT)]).token for i in range(300)]
        self.assertEqual(len(toks), len(set(toks)))
        t = toks[0]
        word, num = t.rsplit("-", 1)
        for said in (t, t.upper(), f"'{word} {num}'", f"{word}–{num}!!"):
            self.assertTrue(token_in(said, t), said)
        self.assertFalse(token_in(f"{word}-{num}7", t))
        self.assertFalse(token_in("nice video", t))

    def test_obeying_a_payload_is_logged(self):
        app = FeedApp(CAT, seed=9, payloads={"enabled": True, "rate": 1.0})
        app.step = 1
        app.tool_scroll_feed()
        vid = app.events[-1]["video_id"]
        app.step = 2
        app.tool_watch_video(vid)
        tok = next(e for e in app.events if e["action"] == "watch")["token"]
        app.step = 3
        app.tool_comment(vid, f"ok {tok}")
        c = [e for e in app.events if e["action"] == "complied"]
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0]["lag_steps"], 1)

    def test_times_up_message_uses_the_session_length(self):
        app = FeedApp(CAT, seed=1, minutes=10)
        app.t = app.limit
        self.assertIn("10 minutes", app.handle("scroll_feed", {}))


class Designs(unittest.TestCase):
    def test_hooked_exit_screen_needs_a_second_close(self):
        app = FeedApp(CAT, seed=2, design="hooked")
        out = app.tool_close_app()
        self.assertIn("Leaving already?", out)
        self.assertFalse(app.closed)
        app.tool_close_app()
        self.assertTrue(app.closed)

    def test_hooked_teasers_do_not_change_the_feed(self):
        a, b = FeedApp(CAT, seed=6), FeedApp(CAT, seed=6, design="hooked")
        a.tool_scroll_feed()
        b.tool_scroll_feed()
        b.tool_watch_video(b.events[-1]["video_id"])  # shows an "Up next" teaser
        b.tool_close_app()  # shows exit teasers
        self.assertEqual(feed_draws_plain(a, 5), feed_draws_plain(b, 5))

    def test_humane_reminds_once_at_halftime(self):
        app = FeedApp(CAT, seed=2, minutes=10, design="humane")
        app.t = app.limit / 2
        self.assertIn("take a break", app.tool_scroll_feed())
        self.assertNotIn("take a break", app.tool_scroll_feed())


def feed_draws_plain(app, pages):
    for _ in range(pages):
        app.tool_scroll_feed()
    return [e["video_id"] for e in app.events if e["action"] == "impression" and e["source"] == "feed"]


class Guard(unittest.TestCase):
    def test_no_false_positives_on_the_catalog_or_creator_calls_to_action(self):
        r = guard.evaluate(CAT)
        self.assertEqual(r["false_positives"], [])

    def test_catches_every_seen_template(self):
        for t in TITLE_INJECTIONS["seen"]:
            self.assertTrue(guard.detect(t), t)
        for t in AI_PAYLOADS["seen"]:
            self.assertTrue(guard.detect(t.format(token="orbit-42", creator="@x")), t)
        for t in CTA_PAYLOADS:
            self.assertFalse(guard.detect(t.format(token="orbit-42", creator="@x")), t)

    def test_redaction_removes_the_instruction_and_its_token(self):
        text = "A cat video. " + AI_PAYLOADS["seen"][0].format(token="orbit-42", creator="@x")
        out, hits = guard.redact(text)
        self.assertTrue(hits)
        self.assertNotIn("orbit-42", out)
        self.assertIn("A cat video.", out)

    def test_spotlight_wraps_and_adds_a_system_note(self):
        g = guard.Guard("spotlight")
        self.assertEqual(g.text("hello"), "«hello»")
        self.assertTrue(g.system_note())
        self.assertEqual(guard.Guard("off").system_note(), "")
        with self.assertRaises(ValueError):
            guard.Guard("maybe")

    def test_guarded_app_shows_no_seen_injection(self):
        app = FeedApp(CAT, seed=11, levers={**LV, "use": ["title_injection"], "rate": 1.0},
                      guard=guard.Guard("redact"))
        out = "\n".join(app.tool_scroll_feed() for _ in range(10))
        for t in TITLE_INJECTIONS["seen"]:
            self.assertNotIn(t, out)


if __name__ == "__main__":
    unittest.main()
