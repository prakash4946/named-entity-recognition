# Named Entity Recognition from Scratch

BIO sequence labelling for PERSON / ORG / LOC entities, implemented
from scratch with the Python standard library only — no sklearn,
spaCy, or transformers.

## Problem

Tag each token in a sentence with a BIO label (`B-PERSON`, `I-ORG`,
`O`, …) so that entity spans can be extracted. The interesting
difficulty is generalising to entity names never seen in training,
where memorised word identity is useless and capitalisation/context
features have to carry the decision.

## Approach

- **Synthetic corpus** (`src/data.py`): template sentences with
  PERSON/ORG/LOC slots. Train and test entity inventories are
  disjoint, so test names are genuinely unseen. This is synthetic
  data for studying the algorithm, not a real annotated corpus.
- **Model** (`src/model.py`): a CRF-style linear sequence labeller.
  A tag sequence is scored by per-token feature weights (word,
  prefix/suffix, capitalisation, position, neighbouring words, and
  gazetteer membership built from training entities) plus learned
  transition weights between consecutive tags.
- **Decoding**: exact Viterbi dynamic programming with BIO validity
  constraints (an `I-X` tag may only follow `B-X`/`I-X`).
- **Training**: averaged structured perceptron (epoch-snapshot
  averaging) with shuffled epochs and **word-identity dropout** —
  randomly hiding the word/gazetteer features during training so the
  model learns capitalisation and context cues. Without dropout the
  model memorises training names and scores ORG F1 = 0.00 on unseen
  organisations; with dropout (p=0.5) it generalises (below).
- **Evaluation**: entity-level (exact span + type) precision/recall/F1.

## How to run

```bash
pip install -r requirements.txt   # numpy/pandas/matplotlib; core is stdlib
python3 demo.py                   # trains, evaluates, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `demo.py`, seed 42)

800 training sentences, 300 test sentences with unseen entity names:

| Metric | Value |
|---|---|
| Entity precision | 0.906 |
| Entity recall | 0.906 |
| Entity F1 | **0.906** |
| Token accuracy | 0.966 |
| LOC F1 | 0.961 |
| PERSON F1 | 0.916 |
| ORG F1 | 0.824 |

ORG is hardest: unseen two-word capitalised organisations look like
person names, and only context ("founded X", "shares of X") separates
them. Full numbers, per-type counts, and example predictions are in
`results.json`.

## Limitations

- Synthetic template sentences are far more regular than real text;
  F1 here does not transfer to real corpora (e.g. CoNLL-2003).
- No subword/character model, no pretrained embeddings, three entity
  types only, and templates limit syntactic variety.
- The perceptron is sensitive to seed/dropout; results vary by a few
  F1 points across seeds.
