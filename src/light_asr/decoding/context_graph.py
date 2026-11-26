"""Aho-Corasick ContextGraph with Failure-Link Score Rollback (Icefall / Sherpa-ONNX style).

Fixes false-positive hotword hallucinations caused by naive prefix boosting:
  - As a beam matches successive syllables/tokens of a hotword, it receives incremental bonus.
  - If the next token diverges and follows a failure link before completing the hotword,
    the graph automatically returns a NEGATIVE delta rolling back the previously awarded
    partial prefix bonus (`node.node_score - target.node_score`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class ContextNode:
    node_id: int
    token: str = ""
    children: dict[str, ContextNode] = field(default_factory=dict)
    fail: ContextNode | None = None
    node_score: float = 0.0     # cumulative partial score on this prefix
    output_score: float = 0.0   # permanent bonus locked upon reaching a complete hotword
    is_end: bool = False


class ContextGraph:
    """Syllable-level Aho-Corasick contextual biasing automaton with failure rollback."""

    def __init__(self, default_score: float = 2.0) -> None:
        self.default_score = default_score
        self.root = ContextNode(node_id=0)
        self._next_id = 1
        self._built = False

    def build(self, phrases: list[str] | list[tuple[str, float]]) -> None:
        self.root = ContextNode(node_id=0)
        self._next_id = 1

        for item in phrases:
            if isinstance(item, tuple):
                phrase, score = item
            else:
                phrase, score = item, self.default_score
            tokens = phrase.strip().lower().split()
            if not tokens:
                continue
            step_score = score / len(tokens)
            cur = self.root
            acc = 0.0
            for tok in tokens:
                acc += step_score
                nxt = cur.children.get(tok)
                if nxt is None:
                    nxt = ContextNode(node_id=self._next_id, token=tok, node_score=acc)
                    self._next_id += 1
                    cur.children[tok] = nxt
                else:
                    nxt.node_score = max(nxt.node_score, acc)
                cur = nxt
            cur.is_end = True
            cur.output_score = max(cur.output_score, score)

        # Build Aho-Corasick failure links via BFS
        q: deque[ContextNode] = deque()
        self.root.fail = self.root
        for child in self.root.children.values():
            child.fail = self.root
            q.append(child)

        while q:
            cur = q.popleft()
            for tok, nxt in cur.children.items():
                f = cur.fail
                while f is not self.root and tok not in f.children:  # type: ignore[union-attr]
                    f = f.fail
                nxt.fail = f.children.get(tok, self.root)  # type: ignore[union-attr]
                if nxt.fail.is_end:
                    nxt.is_end = True
                    nxt.output_score = max(nxt.output_score, nxt.fail.output_score)
                q.append(nxt)

        self._built = True

    def forward_one_step(
        self, state: ContextNode, syllable: str
    ) -> tuple[float, ContextNode]:
        """Advance state by one syllable and return (score_delta, next_state).

        When diverging off a partial match via failure links, `score_delta` is negative,
        cleanly revoking the uncompleted partial prefix bonus!
        """
        if not self._built:
            return 0.0, self.root

        cur = state
        tok = syllable.strip().lower()
        while cur is not self.root and tok not in cur.children:
            cur = cur.fail  # type: ignore[assignment]

        nxt = cur.children.get(tok, self.root)

        if nxt.is_end:
            # Lock the full hotword bonus (subtracting whatever partial score was already paid)
            # and reset partial node_score debt by returning to root or continuing smoothly.
            delta = nxt.output_score - state.node_score
            # If nxt has no outgoing extensions, jump cleanly back to root so future tokens don't
            # roll back a completed hotword!
            next_node = nxt if nxt.children else self.root
            if next_node is self.root:
                return delta, self.root
            # Keep nxt as state with node_score = 0 already paid (so extending won't double-pay)
            return delta, nxt

        # Partial match or failure fallback: delta = new_partial - old_partial (negative on rollback!)
        delta = nxt.node_score - state.node_score
        return delta, nxt

    def finalize(self, state: ContextNode) -> float:
        """At end of utterance, roll back any uncompleted partial hotword bonus."""
        if not self._built or state.is_end:
            return 0.0
        return -state.node_score
