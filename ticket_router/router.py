"""Ticket router: finds similar past tickets and routes to the team that owned them.

Pipeline (same shape as the agent described in the README):
  1. RETRIEVE  - TF-IDF vectors + cosine similarity -> top-k most similar past tickets
  2. DECIDE    - similarity-weighted vote over those tickets' owning team
  3. SCORE     - map vote share + lead over runner-up to a 1-5 confidence
  4. EXPLAIN   - a comment saying why (template by default, optional LLM)
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_BODY_CHARS = 2000  # long stack traces add noise, not signal


def ticket_text(title: str, body: str) -> str:
    # Title is repeated so it counts more than the (noisy) body.
    return f"{title} {title} {str(body)[:MAX_BODY_CHARS]}"


@dataclass
class Evidence:
    title: str
    team: str
    similarity: float


@dataclass
class Routing:
    team: str
    confidence: int            # 1 (guess) .. 5 (very sure)
    vote_share: float          # winner's share of total vote weight
    margin: float              # winner share - runner-up share
    evidence: list[Evidence] = field(default_factory=list)
    comment: str = ""


def confidence_from(vote_share: float, margin: float, top_sim: float) -> int:
    """Turn raw signals into 1-5.

    Thresholds are deliberately simple and live in one place so they can be
    tuned on a validation split (see scripts/calibrate.py), never on the test set.
    """
    if top_sim < 0.05:           # nothing similar exists -> we are guessing
        return 1
    score = 0.6 * vote_share + 0.4 * min(margin * 2, 1.0)
    for level, cut in ((5, 0.85), (4, 0.70), (3, 0.55), (2, 0.40)):
        if score >= cut:
            return level
    return 1


class TicketRouter:
    def __init__(self, k: int = 10, power: float = 2.0):
        self.k = k
        self.power = power  # >1 makes very similar tickets count much more than weakly similar ones
        self.vec = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5,
            stop_words="english", token_pattern=r"(?u)\b[A-Za-z_][A-Za-z0-9_\.]+\b",
        )

    def fit(self, titles, bodies, teams):
        self.teams = np.asarray(teams)
        self.titles = list(titles)
        self.X = self.vec.fit_transform([ticket_text(t, b) for t, b in zip(titles, bodies)])
        return self

    def route(self, title: str, body: str = "") -> Routing:
        q = self.vec.transform([ticket_text(title, body)])
        sims = (self.X @ q.T).toarray().ravel()
        top = np.argsort(-sims)[: self.k]
        weights: dict[str, float] = defaultdict(float)
        for i in top:
            weights[self.teams[i]] += max(sims[i], 0.0) ** self.power
        total = sum(weights.values())
        evidence = [Evidence(self.titles[i], str(self.teams[i]), float(sims[i])) for i in top[:5]]
        if total == 0:  # no overlap with any past ticket at all
            fallback = str(self.teams[top[0]])
            r = Routing(fallback, 1, 0.0, 0.0, evidence)
            r.comment = explain(r, title)
            return r
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])
        team, w = ranked[0]
        share = w / total
        runner = ranked[1][1] / total if len(ranked) > 1 else 0.0
        r = Routing(team, confidence_from(share, share - runner, float(sims[top[0]])),
                    share, share - runner, evidence)
        r.comment = explain(r, title)
        return r

    def route_many(self, titles, bodies):
        return [self.route(t, b) for t, b in zip(titles, bodies)]


def explain(r: Routing, title: str) -> str:
    """Template comment - always available, no API key needed."""
    lines = [f"Routing to **{r.team}** (confidence {r.confidence}/5).",
             f"{r.vote_share:.0%} of the weight among the most similar past tickets points to this team.",
             "Most similar past tickets:"]
    for e in r.evidence[:3]:
        lines.append(f"  - [{e.team}] {e.title[:80]}  (similarity {e.similarity:.2f})")
    if r.confidence <= 2:
        lines.append("Low confidence: please have a human check before acting.")
    return "\n".join(lines)
