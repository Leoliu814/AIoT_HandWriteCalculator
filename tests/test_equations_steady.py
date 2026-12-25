"""The votes behind the live reading and the capture button: papermind.equations.steady.

Only made-up frame results and a fake clock: no image, model or camera.
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from papermind.equations import steady  # noqa: E402
from papermind.equations.pipeline import GUIDE  # noqa: E402

A, B, C = "3x+5=20", "3x+5=26", "8x+5=20"
WINDOW = 2.55  # off the 0.1 s grid of the fake clock: it holds the last 26 votes, never a tie at its edge


def frame(*texts, score=0.95, ms=80.0):
    """A frame result as EquationReader.detect() returns it for a page of these lines."""
    lines = [
        dict(normalized=text, text=text, score=score, repaired=False, quad=[[0.0, 0.0], [1.0, 0.0], [1.0, 0.1], [0.0, 0.1]])
        for text in texts
    ]
    found = bool(lines)
    answer = "|".join(texts)
    return dict(
        found=found,
        lines=lines,
        kind="equation" if found else "unknown",
        solution={"x": answer} if found else None,
        answer=answer,
        display=answer,
        steps=["%s -> %s" % (answer, answer)] if found else [],
        issue="" if found else GUIDE,
        stable=False,
        run=1,
        ms=ms,
        timing={"total": ms},
        located=len(lines),
        backend="fake",
        mode="auto",
    )


class Clock:
    """A fake monotonic clock: call it for the time, tick() to move it."""

    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def tick(self, step=0.1):
        self.now += step
        return self.now


def play(filter_, results, step=0.1):
    """Feed results to a Steady, one frame every step seconds. Returns what it displayed."""
    clock = Clock()
    filter_.clock = clock
    return [filter_.update(result, clock.tick(step)) for result in results]


def capture(results, step=0.1, **options):
    """Feed results to a Capture. Returns (capture, the done flag after each frame)."""
    clock = Clock()
    holding = steady.Capture(clock=clock, **options)
    return holding, [holding.feed(result, clock.tick(step)) for result in results]


def shown(states):
    """The first line on display in each state; None where nothing is."""
    return [state["lines"][0]["normalized"] if state["found"] else None for state in states]


def turnovers(sequence):
    """Where what is on display changes."""
    return [index for index in range(1, len(sequence)) if sequence[index] != sequence[index - 1]]


def live():
    return steady.Steady(window=WINDOW)


class VoteTests(unittest.TestCase):
    def test_the_key_is_the_line_texts_whatever_their_order(self):
        self.assertEqual(steady.reading_key(frame("3x+5=20", "f(x)=2x+1")), ("3x+5=20", "f(x)=2x+1"))
        self.assertEqual(steady.reading_key(frame("f(x)=2x+1", "3x+5=20")), ("3x+5=20", "f(x)=2x+1"))
        self.assertEqual(steady.reading_key(frame()), ())
        self.assertEqual(steady.reading_key({"lines": []}), ())

    def test_confidence_is_the_geometric_mean_of_the_line_scores(self):
        self.assertAlmostEqual(steady.confidence(frame(A, score=0.8)), 0.8)
        self.assertAlmostEqual(steady.confidence(frame(A, B, score=0.8)), 0.8)
        self.assertEqual(steady.confidence(frame()), 1.0)
        mixed = frame(A, B)
        mixed["lines"][0]["score"] = 0.5
        mixed["lines"][1]["score"] = 1.0
        self.assertAlmostEqual(steady.confidence(mixed), math.sqrt(0.5))  # a weak line pulls hard
        broken = frame(A)
        broken["lines"][0]["score"] = 0.0
        self.assertAlmostEqual(steady.confidence(broken), 0.0, places=5)

    def test_tally_ranks_by_weighted_score_and_averages_the_confidence(self):
        clock = Clock()
        votes = [
            steady._vote(frame(A, score=0.9), clock.tick(1.0)),
            steady._vote(frame(B, score=0.5), clock.tick(1.0)),
            steady._vote(frame(A, score=0.99), clock.tick(1.0)),
        ]
        first, second = steady.tally(votes, clock())
        self.assertEqual((first["key"], first["votes"]), (("3x+5=20",), 2))
        self.assertAlmostEqual(first["score"], 1.89)
        self.assertAlmostEqual(first["share"], 2 / 3)  # shares are counted; the weight only orders
        self.assertAlmostEqual(first["confidence"], (0.81 + 0.9801) / 1.89)
        self.assertEqual(first["line_confidence"], [round((0.81 + 0.9801) / 1.89, 4)])
        self.assertEqual((second["key"], second["votes"]), (("3x+5=26",), 1))
        self.assertAlmostEqual(second["share"], 1 / 3)

    def test_tally_keeps_the_newest_frame_of_a_reading(self):
        clock = Clock()
        votes = [steady._vote(frame(A, ms=10.0), clock.tick()), steady._vote(frame(A, ms=20.0), clock.tick())]
        self.assertEqual(steady.tally(votes, clock())[0]["result"]["ms"], 20.0)

    def test_old_votes_are_left_out_only_when_a_window_is_given(self):
        clock = Clock()
        votes = [steady._vote(frame(A), clock.tick(1.0)), steady._vote(frame(B), clock.tick(5.0))]
        self.assertEqual([group["key"] for group in steady.tally(votes, clock())], [("3x+5=20",), ("3x+5=26",)])
        self.assertEqual([group["key"] for group in steady.tally(votes, clock(), window=2.0)], [("3x+5=26",)])
        self.assertEqual(steady.tally(votes, clock.tick(1.0), window=0.1), [])  # both are older by now
        self.assertEqual(steady.tally([], clock()), [])

    def test_a_tie_goes_to_the_lower_text(self):
        clock = Clock()
        votes = [steady._vote(frame(B), clock.tick()), steady._vote(frame(A), clock.tick())]
        self.assertEqual([group["key"] for group in steady.tally(votes, clock())], [("3x+5=20",), ("3x+5=26",)])

    def test_a_vote_counts_a_little_even_without_confidence(self):
        clock = Clock()
        unreadable = frame(A)
        unreadable["lines"][0]["score"] = 0.0
        self.assertEqual(steady.tally([steady._vote(unreadable, clock.tick())], clock())[0]["score"], steady.MIN_WEIGHT)


class SteadyTests(unittest.TestCase):
    def test_a_clean_page_is_shown_after_three_votes_and_reported_stable(self):
        states = play(live(), [frame(A)] * 6)
        self.assertEqual([state["status"] for state in states], ["reading", "reading"] + ["stable"] * 4)
        self.assertEqual([state["found"] for state in states], [False, False] + [True] * 4)
        last = states[-1]
        self.assertEqual((last["support"], last["votes"], last["window_votes"]), (1.0, 6, 6))
        self.assertEqual((last["confidence"], last["run"], last["held"]), (0.95, 6, 0.3))
        self.assertEqual((last["lines"][0]["normalized"], last["answer"], last["steps"][0]), (A, A, A + " -> " + A))
        self.assertEqual((last["candidates"], last["issue"], last["window"]), ([], "", WINDOW))
        self.assertEqual(last["status"], "stable")
        self.assertEqual(states[0]["status"], "reading")  # seen once: reading, not "nothing there"

    def test_jitter_keeps_the_plurality_on_display(self):
        wrong = ["%d x 1" % index for index in range(30)]  # a different wrong reading every time
        results = [frame(A) if index % 10 < 7 else frame(wrong[index]) for index in range(30)]  # 70 % right
        states = play(live(), results)
        self.assertEqual(set(shown(states[2:])), {A})
        self.assertTrue(all(state["found"] for state in states[2:]))
        self.assertTrue(0.6 <= states[-1]["support"] <= 0.7)  # 17 of the last 26 votes
        self.assertEqual(states[-1]["status"], "reading")  # on display, but under the stable share
        self.assertEqual(states[-1]["candidates"], [])  # every other frame read something else

        states = play(live(), [frame(A) if index % 10 < 7 else frame(B) for index in range(30)])
        self.assertEqual(set(shown(states[2:])), {A})
        self.assertEqual(states[-1]["candidates"], [{"lines": [B], "share": 0.346, "answer": B}])

    def test_one_wrong_frame_is_never_shown(self):
        states = play(live(), [frame(A)] * 4 + [frame(B)] + [frame(A)] * 8)
        self.assertEqual(set(shown(states[2:])), {A})
        self.assertEqual(states[4]["candidates"], [{"lines": [B], "share": 0.2, "answer": B}])

    def test_a_new_page_needs_a_clear_lead_to_replace_the_old_one(self):
        states = play(live(), [frame(A)] * 12 + [frame(B)] * 20)
        sequence = shown(states)
        # B first leads A by 1.25 in the window at its 15th frame, 1.4 s after it appeared
        self.assertEqual(turnovers(sequence), [2, 26])
        self.assertEqual(sequence[2:26], [A] * 24)
        self.assertEqual(set(sequence[26:]), {B})
        self.assertEqual(states[26]["support"], 1.0)  # A's votes went out with A
        self.assertEqual(states[-1]["status"], "stable")

    def test_flip_flopping_readings_turn_the_display_over_once(self):
        states = play(live(), [frame(A)] * 6 + [frame(B), frame(C)] * 20)
        sequence = shown(states)
        # B leads A, then B and C alternate without a lead over each other: B stays
        self.assertEqual(turnovers(sequence), [2, 20])
        self.assertEqual((sequence[19], sequence[-1]), (A, B))
        self.assertAlmostEqual(states[-1]["support"], 0.5, places=3)
        self.assertEqual(states[-1]["status"], "reading")
        self.assertEqual(states[-1]["candidates"][0]["lines"], [C])

    def test_nothing_found_outnumbers_the_display_and_clears_it(self):
        states = play(live(), [frame(A)] * 6 + [frame()] * 30)
        sequence = shown(states)
        self.assertEqual(sequence[:14], [None, None] + [A] * 12)
        self.assertEqual(sequence[14:], [None] * 22)  # nine empty frames against six: one and a half
        self.assertEqual((states[14]["status"], states[-1]["status"]), ("none", "none"))
        self.assertEqual((states[-1]["issue"], states[-1]["candidates"]), (GUIDE, []))

    def test_a_page_found_in_half_of_the_frames_stays_on_display(self):
        states = play(live(), [frame(A), frame()] * 20)  # a shaking hand: every other frame is unreadable
        self.assertEqual(shown(states), [None] * 4 + [A] * 36)
        self.assertEqual(states[-1]["support"], 0.5)
        self.assertEqual(states[-1]["status"], "reading")

    def test_the_display_clears_when_its_share_sinks_under_a_quarter(self):
        wrong = ["%d x 1" % index for index in range(24)]  # every later frame reads something else
        states = play(live(), [frame(A)] * 6 + [frame(text) for text in wrong])
        sequence = shown(states)
        self.assertEqual(sequence[2:24], [A] * 22)
        self.assertEqual(sequence[24:], [None] * 6)  # 6 of 25 votes

    def test_the_display_clears_when_its_votes_left_the_window(self):
        clock = Clock()
        filter_ = steady.Steady(clock=clock)
        for _ in range(4):
            state = filter_.update(frame(A), clock.tick())
        self.assertTrue(state["found"])
        state = filter_.update(frame(), clock.tick(3.0))  # the camera stalled for longer than the window
        self.assertEqual((state["found"], state["status"]), (False, "none"))

    def test_crisp_frames_outweigh_doubtful_ones(self):
        doubtful_first = play(live(), [frame(B, score=0.5)] * 5 + [frame(A, score=0.99)] * 5)
        self.assertEqual(shown(doubtful_first), [None, None] + [B] * 6 + [A] * 2)  # four crisp frames take over
        crisp_first = play(live(), [frame(A, score=0.99)] * 5 + [frame(B, score=0.5)] * 5)
        self.assertEqual(shown(crisp_first), [None, None] + [A] * 8)
        self.assertEqual(crisp_first[-1]["support"], 0.5)  # but the shares are counted, not weighted

    def test_line_confidence_is_averaged_over_the_votes(self):
        results = [frame(A, score=score) for score in (0.8, 1.0, 0.9)]
        states = play(live(), results)
        mean = (0.64 + 1.0 + 0.81) / (0.8 + 1.0 + 0.9)  # each vote weighs what its score is
        self.assertAlmostEqual(states[-1]["lines"][0]["score"], mean, places=3)
        self.assertAlmostEqual(states[-1]["confidence"], mean, places=3)

    def test_other_readings_are_reported_until_they_are_noise(self):
        states = play(live(), [frame(A)] * 8 + [frame(B)] * 2)
        self.assertEqual(states[-1]["candidates"], [{"lines": [B], "share": 0.2, "answer": B}])
        states = play(live(), [frame(A)] * 19 + [frame(B)])
        self.assertEqual(states[-1]["candidates"], [])  # one frame in twenty is noise

    def test_two_equal_readings_do_not_qualify(self):
        states = play(steady.Steady(window=WINDOW, lead=2.0), [frame(A), frame(B)] * 8)
        self.assertEqual(set(shown(states)), {None})
        self.assertEqual(states[-1]["status"], "reading")
        self.assertEqual([item["lines"] for item in states[-1]["candidates"]], [[A], [B]])

    def test_a_reading_that_left_only_comes_back_with_new_frames(self):
        # A is on display, then loses to "nothing" (twelve frames against eight) while eight of
        # its votes are still in the window: they are dropped, so it cannot flash back on.
        states = play(live(), [frame(A)] * 6 + [frame()] * 2 + [frame(A)] * 2 + [frame()] * 20)
        sequence = shown(states)
        self.assertEqual(turnovers(sequence), [2, 19])
        self.assertEqual(sequence[19:], [None] * 11)
        self.assertEqual((states[19]["status"], states[19]["window_votes"]), ("none", 12))
        self.assertEqual(states[19]["candidates"], [])

        states = play(live(), [frame(A)] * 6 + [frame()] * 9 + [frame(A)] * 8)
        self.assertEqual(shown(states)[14:20], [None] * 6)  # out at the ninth empty frame...
        self.assertEqual(shown(states)[20:], [A] * 3)  # ...back with six new frames: 40 % of the window

    def test_line_order_does_not_split_the_votes(self):
        states = play(live(), [frame(A, C), frame(C, A)] * 4)
        self.assertEqual([state["found"] for state in states], [False, False] + [True] * 6)
        for state in states[2:]:
            self.assertEqual(sorted(line["normalized"] for line in state["lines"]), [A, C])

    def test_the_frame_times_stay_live(self):
        states = play(live(), [frame(A, ms=80.0)] * 3 + [frame(ms=5.0)])
        self.assertEqual((states[2]["ms"], states[3]["ms"]), (80.0, 5.0))
        self.assertEqual((states[2]["located"], states[3]["located"]), (1, 0))
        self.assertEqual(states[3]["timing"], {"total": 5.0})

    def test_reset_forgets_the_frames_and_the_display(self):
        filter_ = live()
        play(filter_, [frame(A)] * 5)
        filter_.reset()
        states = play(filter_, [frame(A)] * 2)
        self.assertEqual(shown(states), [None, None])

    def test_the_input_result_is_not_changed(self):
        result = frame(A)
        before = repr(result)
        play(live(), [result] * 5)
        self.assertEqual(repr(result), before)
        self.assertFalse(result["stable"])


class CaptureTests(unittest.TestCase):
    def test_a_clear_page_is_frozen_with_its_support(self):
        holding, flags = capture([frame(A)] * 6, duration=0.55)
        self.assertEqual(flags, [False] * 5 + [True])  # 0.6 s after the press, six frames
        result = holding.result
        self.assertEqual((result["ok"], result["stable"], result["message"]), (True, True, ""))
        self.assertEqual((result["lines"][0]["normalized"], result["answer"]), (A, A))
        self.assertEqual((result["support"], result["votes"], result["frames"], result["seconds"]), (1.0, 6, 6, 0.6))
        self.assertEqual(result["candidates"], [])

    def test_a_disputed_capture_says_so_and_keeps_the_leader(self):
        holding, flags = capture([frame(A), frame(B)] * 4, duration=0.55)
        self.assertEqual(flags, [False] * 5 + [True] * 3)
        result = holding.result
        self.assertEqual((result["ok"], result["stable"]), (False, False))
        self.assertEqual(result["lines"][0]["normalized"], A)  # a tie goes to the lower text
        self.assertAlmostEqual(result["support"], 0.5)
        self.assertIn("读数不一致", result["message"])
        self.assertIn("50%", result["message"])
        self.assertEqual(result["candidates"], [{"lines": [B], "share": 0.5, "answer": B}])

    def test_feeding_after_the_capture_changes_nothing(self):
        clock = Clock()
        holding = steady.Capture(duration=0.3, clock=clock)
        for _ in range(4):
            holding.feed(frame(A), clock.tick())
        result = holding.result
        self.assertTrue(result["ok"])
        self.assertTrue(holding.feed(frame(B), clock.tick()))
        self.assertEqual(holding.result, result)

    def test_nothing_read_is_reported_not_frozen(self):
        holding, _ = capture([frame()] * 4, duration=0.35)
        result = holding.result
        self.assertEqual((result["ok"], result["found"], result["lines"], result["answer"]), (False, False, [], ""))
        self.assertEqual((result["frames"], result["message"]), (4, steady.UNREAD))

    def test_a_minority_of_empty_frames_does_not_stop_a_capture(self):
        holding, _ = capture([frame(A), frame(), frame(A), frame(A), frame(A), frame()], duration=0.55)
        self.assertTrue(holding.result["ok"])
        self.assertAlmostEqual(holding.result["support"], 4 / 6, places=3)  # "nothing found" votes too

    def test_the_capture_waits_for_enough_frames(self):
        clock = Clock()
        holding = steady.Capture(duration=0.3, min_frames=4, clock=clock)
        self.assertFalse(holding.feed(frame(A), clock.tick(0.4)))  # the time is up, the frames are not
        self.assertFalse(holding.feed(frame(A), clock.tick(0.6)))
        self.assertFalse(holding.feed(frame(A), clock.tick(0.1)))
        self.assertTrue(holding.feed(frame(A), clock.tick(0.1)))
        self.assertTrue(holding.result["ok"])
        self.assertEqual(holding.result["frames"], 4)

    def test_the_capture_gives_up_after_max_wait(self):
        clock = Clock()
        holding = steady.Capture(duration=5.0, min_frames=4, max_wait=2.0, clock=clock)
        self.assertFalse(holding.feed(frame(A), clock.tick(1.0)))
        self.assertTrue(holding.feed(frame(A), clock.tick(1.1)))  # 2.1 s: two frames, four needed
        self.assertFalse(holding.result["ok"])
        self.assertEqual(holding.result["message"], "只读到 2 帧，不足以判断，请对准纸面后重新采集")

    def test_a_capture_that_saw_nothing_ends_at_the_wait_limit(self):
        clock = Clock()
        holding = steady.Capture(duration=1.0, max_wait=0.5, clock=clock)
        self.assertTrue(holding.feed(frame(), clock.tick(0.6)))
        self.assertEqual((holding.result["frames"], holding.result["message"]), (1, steady.UNREAD))


if __name__ == "__main__":
    unittest.main()
