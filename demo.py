"""Train the sequence labeller on synthetic data and evaluate it.

Writes results.json with entity-level precision/recall/F1 on a test
split whose entity names never appear in training.
"""
import json
from pathlib import Path

from src.data import generate_corpus
from src.model import SequenceLabeller, entity_scores


def main() -> None:
    train = generate_corpus(n=800, split="train", seed=42)
    test = generate_corpus(n=300, split="test", seed=42)
    model = SequenceLabeller()
    history = model.fit(train, epochs=8)
    predicted = [model.predict(ex.tokens) for ex in test]
    scores = entity_scores(test, predicted)
    token_acc = sum(
        p == g for ex, pred in zip(test, predicted)
        for p, g in zip(pred, ex.tags)) / sum(len(ex.tags) for ex in test)

    examples = []
    for ex, pred in list(zip(test, predicted))[:3]:
        examples.append({"tokens": ex.tokens, "gold": ex.tags, "predicted": pred})

    results = {
        "data": "synthetic template sentences; test entity names unseen in training",
        "train_sentences": len(train),
        "test_sentences": len(test),
        "training_sentence_error_rate_by_epoch": [round(h, 4) for h in history],
        "entity_level": scores,
        "token_accuracy": round(token_acc, 4),
        "examples": examples,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print(f"Entity P/R/F1: {scores['precision']:.3f} / "
          f"{scores['recall']:.3f} / {scores['f1']:.3f}")
    print(f"Token accuracy: {token_acc:.3f}")
    for ex in examples:
        print(" ".join(f"{t}/{p}" for t, p in zip(ex["tokens"], ex["predicted"])))
    print("Wrote results.json")


if __name__ == "__main__":
    main()
