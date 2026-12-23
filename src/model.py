"""CRF-style sequence labeller trained with the structured perceptron.

The model scores a tag sequence as the sum of per-token feature weights
(emissions, including gazetteer and capitalisation features) plus
learned transition weights between consecutive tags.  Decoding is exact
Viterbi dynamic programming with BIO validity constraints (an I-X tag
may only follow B-X / I-X).  Training is the averaged structured
perceptron: decode, and if the prediction differs from gold, move
weights toward the gold sequence's features and away from the
predicted sequence's features.  Implemented from scratch with the
standard library only.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .data import TAGS, Example, build_gazetteer, extract_entities

START = "<START>"
MAX_TOKENS = 100_000


def token_features(tokens: list[str], i: int, gazetteer: dict,
                   keep_identity: bool = True) -> list[str]:
    """Feature templates for position ``i`` (CRF-style)."""
    tok = tokens[i]
    lower = tok.lower()
    feats = [
        "bias",
        f"w={lower}" if keep_identity else "w=<UNK>",
        f"suffix3={lower[-3:]}",
        f"prefix2={lower[:2]}",
        f"is_title={tok.istitle()}",
        f"is_upper={tok.isupper()}",
        f"is_alpha={tok.isalpha()}",
        f"has_digit={any(c.isdigit() for c in tok)}",
        f"pos0={i == 0}",
    ]
    if keep_identity:
        for etype in sorted(gazetteer.get(lower, ())):
            feats.append(f"gaz={etype}")
    if i > 0:
        prev = tokens[i - 1]
        feats += [f"prev_w={prev.lower()}", f"prev_title={prev.istitle()}"]
    else:
        feats.append("BOS")
    if i + 1 < len(tokens):
        nxt = tokens[i + 1]
        feats += [f"next_w={nxt.lower()}", f"next_title={nxt.istitle()}"]
    else:
        feats.append("EOS")
    return feats


def _valid(prev: str, tag: str) -> bool:
    if tag.startswith("I-"):
        return prev in (f"B-{tag[2:]}", f"I-{tag[2:]}")
    return True


class SequenceLabeller:
    def __init__(self, gazetteer: dict | None = None):
        self.weights: dict[str, float] = defaultdict(float)
        self.gazetteer = gazetteer or {}

    # -- scoring -----------------------------------------------------
    def _emission(self, feats: list[str], tag: str) -> float:
        return sum(self.weights[f"{f}|{tag}"] for f in feats)

    def _transition(self, prev: str, tag: str) -> float:
        return self.weights[f"trans:{prev}->{tag}"]

    def decode(self, tokens: list[str], word_mask: list[bool] | None = None) -> list[str]:
        """Exact Viterbi decoding with BIO constraints.

        Uses per-step backpointers (O(n * tags) memory) instead of copying
        a path list per state (O(n^2)), and rejects oversized inputs.
        """
        if len(tokens) > MAX_TOKENS:
            raise ValueError(f"at most {MAX_TOKENS} tokens are supported")
        if not tokens:
            return []
        feats = [token_features(tokens, i, self.gazetteer,
                                keep_identity=word_mask[i] if word_mask else True)
                 for i in range(len(tokens))]
        # dp[tag] = best score; backpointers[i][tag] = best previous tag.
        dp = {tag: self._transition(START, tag) + self._emission(feats[0], tag)
              for tag in TAGS if _valid(START, tag)}
        backpointers: list[dict[str, str]] = []
        for i in range(1, len(tokens)):
            new_dp: dict[str, float] = {}
            pointers: dict[str, str] = {}
            for tag in TAGS:
                best_score, best_prev = None, None
                emit = self._emission(feats[i], tag)
                for prev, score in dp.items():
                    if not _valid(prev, tag):
                        continue
                    cand = score + self._transition(prev, tag) + emit
                    if best_score is None or cand > best_score:
                        best_score, best_prev = cand, prev
                if best_score is not None and best_prev is not None:
                    new_dp[tag] = best_score
                    pointers[tag] = best_prev
            dp = new_dp
            backpointers.append(pointers)
        tag = max(dp, key=lambda t: dp[t])
        path = [tag]
        for pointers in reversed(backpointers):
            tag = pointers[tag]
            path.append(tag)
        return list(reversed(path))

    # -- training ----------------------------------------------------
    def _update(self, tokens, gold, pred, lr: float = 1.0, word_mask=None):
        for i, tok in enumerate(tokens):
            feats = token_features(tokens, i, self.gazetteer,
                                   keep_identity=word_mask[i] if word_mask else True)
            for f in feats:
                self.weights[f"{f}|{gold[i]}"] += lr
                self.weights[f"{f}|{pred[i]}"] -= lr
        gold_seq = [START] + gold
        pred_seq = [START] + pred
        for prev_g, tag_g, prev_p, tag_p in zip(
                gold_seq, gold, pred_seq, pred):
            self.weights[f"trans:{prev_g}->{tag_g}"] += lr
            self.weights[f"trans:{prev_p}->{tag_p}"] -= lr

    def fit(self, examples: list[Example], epochs: int = 8,
            word_dropout: float = 0.5, seed: int = 0) -> list[float]:
        """Train with averaged structured perceptron; return epoch errors.

        Weights are snapshotted at the end of each epoch and averaged
        (epoch-snapshot averaging), which stabilises the perceptron
        without tracking a running total after every example.
        """
        if not self.gazetteer:
            self.gazetteer = build_gazetteer(examples)
        totals: dict[str, float] = defaultdict(float)
        history = []
        rng = random.Random(seed)
        for _epoch in range(epochs):
            errors = 0
            order = list(examples)
            rng.shuffle(order)
            for ex in order:
                # Word-identity dropout: randomly hide w=/gazetteer
                # features so the model must use capitalisation and
                # context, which is what generalises to unseen names.
                mask = [rng.random() >= word_dropout for _ in ex.tokens]
                pred = self.decode(ex.tokens, word_mask=mask)
                if pred != ex.tags:
                    errors += 1
                    self._update(ex.tokens, ex.tags, pred, word_mask=mask)
            history.append(errors / max(len(examples), 1))
            for key, val in self.weights.items():
                totals[key] += val
        if epochs:
            self.weights = defaultdict(
                float, {k: v / epochs for k, v in totals.items()})
        return history

    def predict(self, tokens: list[str]) -> list[str]:
        if len(tokens) > MAX_TOKENS:
            raise ValueError(f"at most {MAX_TOKENS} tokens are supported")
        return self.decode(tokens)


def entity_scores(gold_examples: list[Example],
                  predicted_tags: list[list[str]]) -> dict:
    """Entity-level (exact span + type) precision / recall / F1."""
    tp = fp = fn = 0
    per_type: dict[str, dict[str, int]] = {}
    for ex, pred in zip(gold_examples, predicted_tags):
        gold = set(extract_entities(ex.tags))
        guess = set(extract_entities(pred))
        tp += len(gold & guess)
        fp += len(guess - gold)
        fn += len(gold - guess)
        for span in gold | guess:
            bucket = per_type.setdefault(span[0], {"tp": 0, "fp": 0, "fn": 0})
            if span in gold and span in guess:
                bucket["tp"] += 1
            elif span in guess:
                bucket["fp"] += 1
            else:
                bucket["fn"] += 1

    def prf(t, f_p, f_n):
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return round(p, 4), round(r, 4), round(f1, 4)

    p, r, f1 = prf(tp, fp, fn)
    breakdown = {}
    for etype, b in sorted(per_type.items()):
        bp, br, bf = prf(b["tp"], b["fp"], b["fn"])
        breakdown[etype] = {"precision": bp, "recall": br, "f1": bf, **b}
    return {"precision": p, "recall": r, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "per_type": breakdown}
