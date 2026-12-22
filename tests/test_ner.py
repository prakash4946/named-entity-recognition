import unittest

from src.data import extract_entities, generate_corpus
from src.model import SequenceLabeller, entity_scores, token_features


class TestData(unittest.TestCase):
    def test_bio_alignment(self):
        for ex in generate_corpus(50, "train"):
            self.assertEqual(len(ex.tokens), len(ex.tags))

    def test_extract_entities(self):
        tags = ["B-PERSON", "I-PERSON", "O", "B-LOC", "O"]
        self.assertEqual(extract_entities(tags),
                         [("PERSON", 0, 2), ("LOC", 3, 4)])


class TestModel(unittest.TestCase):
    def test_features_include_capitalisation_and_gazetteer(self):
        feats = token_features(["Alice", "joined"], 0, {"alice": {"PERSON"}})
        self.assertIn("is_title=True", feats)
        self.assertIn("gaz=PERSON", feats)

    def test_decode_respects_bio_constraints(self):
        model = SequenceLabeller()
        model.fit(generate_corpus(200, "train"), epochs=3)
        for ex in generate_corpus(30, "test"):
            pred = model.predict(ex.tokens)
            for prev, tag in zip(["O"] + pred, pred):
                if tag.startswith("I-"):
                    self.assertIn(prev, (f"B-{tag[2:]}", f"I-{tag[2:]}"))

    def test_learns_better_than_chance(self):
        train, test = generate_corpus(400, "train"), generate_corpus(150, "test")
        model = SequenceLabeller()
        model.fit(train, epochs=6)
        scores = entity_scores(test, [model.predict(e.tokens) for e in test])
        self.assertGreater(scores["f1"], 0.5)

    def test_entity_scores_perfect(self):
        examples = generate_corpus(10, "train")
        scores = entity_scores(examples, [e.tags for e in examples])
        self.assertEqual(scores["f1"], 1.0)



class TestSecurityBounds(unittest.TestCase):
    def test_predict_rejects_oversized_input(self):
        model = SequenceLabeller()
        with self.assertRaises(ValueError):
            model.predict(["word"] * 100_001)
        with self.assertRaises(ValueError):
            model.decode(["word"] * 100_001)

    def test_long_input_decodes_with_backpointers(self):
        model = SequenceLabeller()
        pred = model.predict(["Alice", "joined", "Acme", "today"] * 1_250)
        self.assertEqual(len(pred), 5_000)

if __name__ == "__main__":
    unittest.main()
