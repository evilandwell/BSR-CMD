import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

from ..category_consensus_review import (
    CategoryReviewConfig, PUBLIC_CATEGORIES, category_from_text,
    choose_category, encode_category_text, review_category, validate_observation,
)


CATEGORIES = PUBLIC_CATEGORIES["cifar10"]


def observation(category="cat", confidence=0.95):
    return {"abstain": False, "category": category, "confidence": confidence,
            "description": f"A {category} has pointed ears and a compact body.",
            "visible_evidence": ["pointed ears", "compact body"]}


class CategoryReviewTests(unittest.TestCase):
    def test_subject_parser_ignores_background_and_no_forced_label(self):
        self.assertEqual(category_from_text("A cat with a bird in the background.", CATEGORIES), "cat")
        self.assertEqual(category_from_text("A white airliner with a rounded body.", CATEGORIES), "airplane")
        self.assertEqual(category_from_text("A pickup truck with a car nearby.", CATEGORIES), "truck")
        self.assertIsNone(category_from_text("A goat with upright ears.", CATEGORIES))

    def test_fine_grained_breed_names_case_and_ambiguous_families(self):
        breeds = PUBLIC_CATEGORIES["imagenet_dogs"]
        self.assertEqual(len(breeds), 15)
        cases = {"maltese DOG, a white companion.": "Maltese dog",
                 "A DOBERMANN pinscher with a narrow muzzle.": "Doberman",
                 "A Belgian sheepdog with long black fur.": "Groenendael",
                 "A sheltie with a feathered coat.": "Shetland sheepdog"}
        for text, expected in cases.items():
            self.assertEqual(category_from_text(text, breeds), expected)
        for text in ("A spaniel with long ears.", "A schnauzer with a beard.",
                     "A retriever with yellow fur.", "A Labrador dog."):
            self.assertIsNone(category_from_text(text, breeds))

    def test_dog_review_uses_breed_rules_instead_of_cifar_resolution(self):
        breeds = PUBLIC_CATEGORIES["imagenet_dogs"]
        class Client:
            validation_retries = 0
            calls = []
            def _call(self, system, content):
                self.calls.append(system)
                return {"abstain": False, "category": "maltese dog", "confidence": 0.95,
                        "visible_evidence": ["long white coat", "short muzzle"],
                        "description": "A Maltese dog has a long white coat and a short muzzle."}
        client = Client()
        with patch("bsr_cmd.category_consensus_review._image_data_uri",
                   return_value="data:image/jpeg;base64,test"):
            result = review_category(client, "opaque.jpg", "Maltese dog", breeds, 0.85)
        self.assertEqual(result["independent"]["category"], "Maltese dog")
        self.assertIn("fine-grained", client.calls[0])
        self.assertNotIn("32x32", client.calls[0])
        self.assertNotIn("cat versus dog", client.calls[0])

    def test_changed_category_requires_two_agreeing_confident_observations(self):
        raw = "A dog has a rounded face."
        review = {"independent": observation(), "confirmation": observation()}
        final, category, reason = choose_category(raw, "dog", review, CATEGORIES, 0.85)
        self.assertEqual(category, "cat")
        self.assertEqual(reason, "two_pass_category_correction")
        self.assertNotEqual(final, raw)
        review["confirmation"] = observation("dog")
        self.assertEqual(choose_category(raw, "dog", review, CATEGORIES, 0.85)[0], raw)
        review["confirmation"] = observation(confidence=0.5)
        self.assertEqual(choose_category(raw, "dog", review, CATEGORIES, 0.85)[0], raw)

    def test_same_category_preserves_original_details(self):
        raw = "A cat with gray stripes and white paws has pointed ears."
        review = {"independent": observation(), "confirmation": None}
        self.assertEqual(choose_category(raw, "cat", review, CATEGORIES, 0.85)[0], raw)

    def test_invalid_category_or_nonfinite_confidence_is_rejected(self):
        for value in (observation("goat"), observation(confidence=float("nan"))):
            with self.assertRaises(ValueError):
                validate_observation(value, CATEGORIES)
        for value in (float("nan"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                CategoryReviewConfig(anchor_weight=value).validate()

    def test_zero_anchor_weight_preserves_description_vectors(self):
        class Encoder:
            def texts(self, texts, **kwargs):
                return np.tile(np.array([[0.6, 0.8]], np.float32), (len(texts), 1))
        result = encode_category_text(Encoder(), ["A cat."], ["cat"], CATEGORIES, 0)
        np.testing.assert_allclose(result, [[0.6, 0.8]], atol=1e-6)

    def test_lexical_mapping_and_cache_do_not_use_sample_labels(self):
        from ..semantic_taxonomy import map_subject_categories
        class Client:
            model, base_url = "test", "https://example.invalid"
            request_timeout, max_retries, validation_retries = 1, 0, 0
            calls = []
            def _call(self, system, content):
                self.calls.append(content)
                items = json.loads(content)
                return {"items": [{"sample_id": x["sample_id"],
                    "category": "ship" if "motorboat" in x["subject_text"] else None,
                    "confidence": 1.0} for x in items]}
        rows = [{"sample_id": 0, "raw_output": "A motorboat with a white hull.",
                 "true_label": "PRIVATE_LABEL_A", "true_label_index": 123},
                {"sample_id": 1, "raw_output": "A goat with a narrow head.",
                 "true_label": "PRIVATE_LABEL_B", "true_label_index": 456}]
        client = Client()
        with tempfile.TemporaryDirectory() as folder, patch(
                "bsr_cmd.semantic_taxonomy.ReviewClient",
                return_value=client):
            cache = Path(folder) / "taxonomy.json"
            first, report = map_subject_categories(rows, [None, None], CATEGORIES,
                                                    client, cache, workers=1)
            self.assertEqual(first, ["ship", None])
            rows[0]["true_label"] = "CHANGED_PRIVATE_LABEL"
            rows[0]["true_label_index"] = 999
            second, _ = map_subject_categories(rows, [None, None], CATEGORIES,
                                               client, cache, workers=1)
            self.assertEqual(second, first)
            self.assertEqual(len(client.calls), 1)
            self.assertNotIn("PRIVATE_LABEL", client.calls[0])
            self.assertNotIn("true_label", client.calls[0])


if __name__ == "__main__":
    unittest.main()
