"""Steady readings from a stream of frame results: weighted votes over a short window.

EquationReader.detect() reads one frame on its own, so its answer changes with every frame:
a crop that shifts by a pixel, a blurred digit, a line that drops out. Over two or three
seconds the right reading usually is the one that comes back most often and with the highest
confidence, so readings vote.

    Steady    the live reading: the votes of the last `window` seconds, and a hold on what is
              shown (a challenger needs a clear lead before it replaces the reading on display).
    Capture   the button: the readings of about `duration` seconds after the press, voted once.

A vote is one frame result, as detect() returned it, weighted by its confidence: the geometric
mean of the line scores. Shares are counted per frame ("17 of the last 26 frames"); the weights
decide between two readings that compete ("a crisp frame counts for more than a blurry one").

    steady = Steady()
    for frame in frames:
        shown = steady.update(reader.detect(frame))

    capture = Capture()
    for frame in frames:
        if capture.feed(reader.detect(frame)):
            break
    frozen = capture.result
"""

import math
import time
from collections import deque

from .pipeline import GUIDE

MIN_WEIGHT = 0.05  # a vote counts at least this much, whatever its confidence
SHOWN_CANDIDATES = 2  # other readings reported next to the one on display
CANDIDATE_SHARE = 0.08  # ... when at least this share of the window voted for them
NOTHING = ()  # the reading of a frame that found no line
UNREAD = "没有读到算式，请对准纸面后重新采集"


def reading_key(result):
    """What a frame read: its line texts as a sorted tuple, () when it found nothing."""
    return tuple(sorted(line.get("normalized") or "" for line in result.get("lines") or []))


def confidence(result):
    """Geometric mean of the line scores of a reading; 1.0 when it found nothing to doubt."""
    scores = [float(line.get("score") or 0.0) for line in result.get("lines") or []]
    if not scores:
        return 1.0
    return math.exp(sum(math.log(max(score, 1e-6)) for score in scores) / len(scores))


def _vote(result, now):
    scores = [float(line.get("score") or 0.0) for line in result.get("lines") or []]
    conf = confidence(result)
    return (now, reading_key(result), max(conf, MIN_WEIGHT), conf, scores, result)


def _group(ranking, key):
    return next((group for group in ranking if group["key"] == key), None)


def tally(votes, now, window=None):
    """Rank votes, best first. Votes older than window seconds are left out (None keeps them
    all). Each group is one reading: dict(key, score, share, votes, confidence, line_confidence,
    result). score is the summed weight (the order of the list), share the counted share of the
    votes, confidence their weighted mean, line_confidence the same per line in reading order,
    and result the newest frame that read it.
    """
    groups, total = {}, 0
    oldest = now - window if window is not None else None
    for vote in votes:
        moment, key, weight, conf, scores, result = vote
        if oldest is not None and moment < oldest:
            continue
        group = groups.get(key)
        if group is None:
            group = groups[key] = dict(key=key, score=0.0, votes=0, confidence=0.0, lines={}, result=result)
        group["score"] += weight
        group["votes"] += 1
        group["confidence"] += weight * conf
        for index, score in enumerate(scores):
            held, weight_sum = group["lines"].get(index, (0.0, 0.0))
            group["lines"][index] = (held + weight * score, weight_sum + weight)
        group["result"] = result  # votes come in order, so the last one is the newest
        total += 1
    ranking = []
    for group in groups.values():
        score = group["score"]
        ranking.append(
            dict(
                key=group["key"],
                score=score,
                votes=group["votes"],
                share=group["votes"] / total if total else 0.0,
                confidence=group["confidence"] / score if score else 0.0,
                line_confidence=[
                    round(group["lines"][index][0] / group["lines"][index][1], 4)
                    if group["lines"][index][1]
                    else 0.0
                    for index in sorted(group["lines"])
                ],
                result=group["result"],
            )
        )
    ranking.sort(key=lambda group: (-group["score"], group["key"]))  # a tie goes to the lower text
    return ranking


def _reading(group):
    """The newest frame of a vote group, its line confidences averaged over all the votes."""
    out = dict(group["result"])
    lines = []
    for index, line in enumerate(out.get("lines") or []):
        item = dict(line)
        if index < len(group["line_confidence"]):
            item["score"] = group["line_confidence"][index]
        lines.append(item)
    out["lines"] = lines
    out.update(support=round(group["share"], 3), confidence=round(group["confidence"], 4), votes=group["votes"])
    return out


def _candidates(ranking, skip=()):
    """Other readings worth showing: their lines, their share of the votes and the answer."""
    out = []
    for group in ranking:
        if not group["key"] or group["key"] in skip or group["share"] < CANDIDATE_SHARE:
            continue
        out.append(
            {
                "lines": [line.get("normalized") or "" for line in group["result"].get("lines") or []],
                "share": round(group["share"], 3),
                "answer": group["result"].get("answer") or "",
            }
        )
        if len(out) >= SHOWN_CANDIDATES:
            break
    return out


def _unread(message):
    """A result that holds nothing: no lines, no solution, and why (as issue and as message)."""
    return dict(
        found=False, lines=[], kind="unknown", solution=None, answer="", display="", steps=[], issue=message,
        stable=False, run=0, support=0.0, confidence=0.0, votes=0, ok=False, message=message, candidates=[],
    )


class Steady:
    """The live reading: what the last window seconds of frames agree on, held until it is
    clearly beaten.

    A reading gets on display with min_votes frames, a share of at least `enter` and a lead of
    `lead` over any other reading. It then stays while its share is at least `hold`, unless
    another reading leads it by the factor `margin` or "nothing found" has `outnumber` times its
    votes. A reading that left the display drops its votes: it only comes back with new frames.
    It is reported stable with a share of at least `stable`.
    """

    def __init__(
        self,
        window=2.5,
        min_votes=3,
        enter=0.4,
        lead=1.5,
        hold=0.25,
        outnumber=1.5,
        margin=1.25,
        stable=0.7,
        clock=time.monotonic,
    ):
        self.window = float(window)
        self.min_votes = max(1, int(min_votes))
        self.enter, self.lead, self.hold, self.outnumber = enter, lead, hold, outnumber
        self.margin, self.stable = margin, stable
        self.clock = clock
        self.votes = deque()
        self.shown = None  # the reading on display (a key); None while nothing qualified
        self.since = None  # when it got on display

    def reset(self):
        """Forget the frames so far and what is on display."""
        self.votes.clear()
        self.shown = self.since = None

    def update(self, result, now=None):
        """Add one frame result and return what is on display now: a result with the same
        fields as detect() returns, plus status (none | reading | stable | invalid), support
        (its share of the frames in the window), confidence (their weighted mean), votes,
        window_votes, held (seconds on display) and candidates (the next readings)."""
        now = self.clock() if now is None else now
        self.votes.append(_vote(result, now))
        while self.votes and self.votes[0][0] < now - self.window:
            self.votes.popleft()
        self._decide(tally(self.votes, now), now)
        return self._state(tally(self.votes, now), result, now)

    def _decide(self, ranking, now):
        """Keep, change or clear what is on display, going by the votes of the window."""
        count = sum(group["votes"] for group in ranking)
        best = next((group for group in ranking if group["key"]), None)  # the leading reading
        nothing = _group(ranking, NOTHING)
        current = _group(ranking, self.shown) if self.shown is not None else None
        if self.shown is not None and current is None:
            self._leave()  # the window no longer holds a vote for it
        elif current is not None:
            rival = best if best is not None and best["key"] != self.shown else None
            if (
                rival is not None
                and rival["votes"] >= self.min_votes
                and rival["score"] >= self.margin * current["score"]
            ):
                self._leave()
                self._show(rival["key"], now)
            elif (
                nothing is not None
                and nothing["votes"] >= self.outnumber * current["votes"]
                or current["share"] < self.hold
                and count >= 2 * self.min_votes
            ):
                self._leave()
        elif best is not None and best["votes"] >= self.min_votes and best["share"] >= self.enter:
            rival = next((group for group in ranking if group["key"] and group["key"] != best["key"]), None)
            if rival is None or best["score"] >= self.lead * rival["score"]:
                self._show(best["key"], now)

    def _show(self, key, now):
        self.shown = key or None
        self.since = now

    def _leave(self):
        """What was on display lost: drop its votes, so it only comes back with new frames."""
        key, self.shown, self.since = self.shown, None, None
        if key is not None:
            self.votes = deque(vote for vote in self.votes if vote[1] != key)

    def _state(self, ranking, frame, now):
        count = sum(group["votes"] for group in ranking)
        best = next((group for group in ranking if group["key"]), None)
        current = _group(ranking, self.shown) if self.shown is not None else None
        if current is not None:
            out = _reading(current)
            settled = current["share"] >= self.stable and current["votes"] >= self.min_votes
            out.update(
                stable=settled,
                run=current["votes"],
                held=round(now - self.since, 2),
                status=("stable" if out.get("solution") else "invalid") if settled else "reading",
                candidates=_candidates(ranking, (current["key"],)),
            )
        else:
            out = _unread(GUIDE)
            # Something is read but did not qualify yet: still reading, not "nothing there".
            out.update(held=0.0, candidates=_candidates(ranking))
            out["status"] = "reading" if best is not None and best["share"] >= self.enter else "none"
        # The times stay those of the frame just read: the reading may be older, the rate is not.
        out.update(
            ms=frame.get("ms"),
            timing=frame.get("timing"),
            located=frame.get("located"),
            mode=frame.get("mode"),
            backend=frame.get("backend"),
            window=self.window,
            window_votes=count,
        )
        return out


class Capture:
    """The button: the readings of the next duration seconds (at least min_frames frames, at
    most max_wait) voted once. The result is frozen; the live reading goes on.

    result has the fields of a frame result plus ok (the leader had at least `agree` of the
    votes and min_frames of them), support, confidence, votes, frames, seconds, message and
    candidates. ok is False and nothing is held when no line was read.
    """

    def __init__(self, duration=1.5, min_frames=3, max_wait=6.0, agree=0.6, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.duration = float(duration)
        self.min_frames = max(1, int(min_frames))
        self.max_wait = float(max_wait)
        self.agree = agree
        self.votes = []
        self.done = False
        self.result = None

    def feed(self, result, now=None):
        """Add the reading of one frame. True once the capture is complete and result is set."""
        if self.done:
            return True
        now = self.clock() if now is None else now
        self.votes.append(_vote(result, now))
        waited = now >= self.started + self.duration and len(self.votes) >= self.min_frames
        if waited or now >= self.started + self.max_wait:
            self.done = True
            self.result = self._freeze(now)
        return self.done

    def _freeze(self, now):
        ranking = tally(self.votes, now)
        leader = ranking[0] if ranking else None
        out = {"frames": len(self.votes), "seconds": round(now - self.started, 2)}
        if leader is None or not leader["key"]:
            return dict(out, **_unread(UNREAD))
        out.update(_reading(leader))
        if leader["votes"] < self.min_frames:
            message = "只读到 %d 帧，不足以判断，请对准纸面后重新采集" % leader["votes"]
        elif leader["share"] < self.agree:
            message = "读数不一致：%.0f%% 的帧是这一结果，请持稳纸面后重新采集" % round(100 * leader["share"])
        else:
            message = ""
        return dict(
            out, stable=not message, ok=not message, message=message, candidates=_candidates(ranking, (leader["key"],))
        )
