"""Offline provider-routing checks; no real credentials, APIs or model loading."""
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .. import semantic_review
from ..category_consensus_review import review_category, PUBLIC_CATEGORIES
from ..model_provider import resolve_model, provider_label, provider_name
from ..vlm_client import ReviewClient
from ..semantic_taxonomy import map_subject_categories


class FakeEncoder:
    dimension, context_length = 3, 77

    def __init__(self, model="ViT-B/32", *args):
        self.name = model

    def token_count(self, text):
        return len(text.split()) + 2

    def texts(self, texts, **kwargs):
        values = np.asarray([[b + 1 for b in hashlib.sha256(t.encode()).digest()[:3]]
                             for t in texts], dtype=np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    def images(self, images):
        assert all(image.mode == "RGB" for image in images)
        return np.tile(np.asarray([1., 0., 0.], dtype=np.float32), (len(images), 1))


class NoAPIClient:
    base_url = "https://example.invalid"

    def __init__(self, **kwargs):
        self.model = kwargs.get("model", "fake")
        self.request_timeout, self.max_retries, self.validation_retries = 1, 0, 0
        self.max_tokens = kwargs.get("max_tokens", 650)

    def _call(self, *args):
        raise AssertionError("No model API may be called in this test")


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.sdk_options = []
        self.reply = {"ok": True}
        def create(**kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.reply)))])
        def constructor(**kwargs):
            self.sdk_options.append(kwargs)
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        self.environment = patch.dict(os.environ, {"DASHSCOPE_API_KEY": "qwen-test-key", "ZHIPU_API_KEY": "glm-test-key"}, clear=True)
        self.modules = patch.dict(sys.modules, {"dotenv": SimpleNamespace(load_dotenv=lambda *a, **k: False),
                                               "openai": SimpleNamespace(OpenAI=constructor)})
        self.environment.start()
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(self.environment.stop)

    def test_model_defaults_and_explicit_selection(self):
        self.assertEqual(resolve_model(), ("qwen", "qwen3.8-flash"))
        self.assertEqual(resolve_model("glm"), ("glm", "glm-4.6v-flashx"))
        self.assertEqual(resolve_model(model="GLM-4.6V-FlashX"), ("glm", "glm-4.6v-flashx"))
        self.assertEqual(resolve_model("deepseek"), ("deepseek", "deepseek-v4.1-flash-1017"))
        self.assertEqual(resolve_model(model="DeepSeek-V4.1-Flash-1017"), ("deepseek", "deepseek-v4.1-flash-1017"))
        with self.assertRaises(ValueError): resolve_model("qwen", "glm-4.6v-flashx")
        with self.assertRaises(ValueError): resolve_model("glm", "qwen3.8-flash")
        with self.assertRaises(ValueError): resolve_model("qwen", "deepseek-v4.1-flash-1017")
        with self.assertRaises(ValueError): resolve_model("glm", "deepseek-v4.1-flash-1017")
        with self.assertRaises(ValueError): resolve_model("deepseek", "qwen3.8-flash")
        with self.assertRaises(ValueError): resolve_model("deepseek", "glm-4.6v-flashx")

    def test_default_qwen_request_preserved(self):
        client = ReviewClient(validation_retries=0)
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,TEST"}},
                   {"type": "text", "text": "Frozen observation."}]
        self.assertEqual(client._call("Original rules.", content), {"ok": True})
        self.assertEqual(self.sdk_options[0]["api_key"], "qwen-test-key")
        self.assertEqual(self.sdk_options[0]["base_url"], "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertEqual(self.calls[0], {"model": "qwen3.8-flash", "messages": [
            {"role": "system", "content": "Original rules."}, {"role": "user", "content": content}],
            "temperature": 0, "max_tokens": 900, "response_format": {"type": "json_object"},
            "extra_body": {"enable_thinking": False}})

    def test_glm_request_adapts_images_without_mutating_observations(self):
        client = ReviewClient(provider="glm", validation_retries=0)
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,TEST"}},
                   {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},
                   {"type": "text", "text": "Frozen observation."}]
        original = copy.deepcopy(content)
        client._call("Original rules.", content)
        self.assertEqual(content, original)
        self.assertEqual(self.sdk_options[0]["api_key"], "glm-test-key")
        self.assertEqual(self.sdk_options[0]["base_url"], "https://open.bigmodel.cn/api/paas/v4")
        self.assertEqual(self.calls[0]["model"], "glm-4.6v-flashx")
        self.assertEqual(self.calls[0]["messages"][0]["content"], "Original rules.")
        self.assertEqual(self.calls[0]["messages"][1]["content"][0]["image_url"]["url"], "TEST")
        self.assertEqual(self.calls[0]["messages"][1]["content"][1]["image_url"]["url"], content[1]["image_url"]["url"])
        self.assertEqual(self.calls[0]["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual(self.calls[0]["response_format"], {"type": "json_object"})

    def test_glm_missing_key_does_not_fall_back_to_qwen(self):
        os.environ.pop("ZHIPU_API_KEY")
        with self.assertRaisesRegex(ValueError, "ZHIPU_API_KEY"):
            ReviewClient(provider="glm")

    def test_deepseek_uses_bailian_key_and_preserves_multimodal_payload(self):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,TEST"}},
                   {"type": "image_url", "image_url": {"url": "https://example.invalid/ref.png"}},
                   {"type": "text", "text": "Frozen observation."}]
        original = copy.deepcopy(content)
        client = ReviewClient(provider="deepseek", validation_retries=0)
        client._call("Original rules.", content)
        self.assertEqual(content, original)
        self.assertEqual(self.sdk_options[0]["api_key"], "qwen-test-key")
        self.assertEqual(self.sdk_options[0]["base_url"], "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertEqual(self.calls[0]["model"], "deepseek-v4.1-flash-1017")
        self.assertEqual(self.calls[0]["messages"], [
            {"role": "system", "content": "Original rules."}, {"role": "user", "content": original}])
        self.assertEqual(self.calls[0]["extra_body"], {"enable_thinking": False})
        self.assertEqual(self.calls[0]["response_format"], {"type": "json_object"})
        self.assertEqual(provider_name(client), "deepseek")
        self.assertEqual(provider_label(client), "DeepSeek")
        self.assertEqual(provider_label(SimpleNamespace(model="deepseek-v4.1-flash-1017")), "DeepSeek")

    def test_deepseek_endpoint_override_and_shared_endpoint(self):
        shared = "https://example-workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        os.environ["QWEN_BASE_URL"] = shared
        self.assertEqual(ReviewClient(provider="deepseek").base_url, shared)
        os.environ["DEEPSEEK_BASE_URL"] = "https://deepseek-endpoint.example.invalid/v1"
        self.assertEqual(ReviewClient(provider="deepseek").base_url,
                         "https://deepseek-endpoint.example.invalid/v1")
        self.assertEqual(ReviewClient(provider="qwen").base_url, shared)

    def test_deepseek_missing_bailian_key_does_not_use_glm_key(self):
        os.environ.pop("DASHSCOPE_API_KEY")
        with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
            ReviewClient(provider="deepseek")

    def test_deepseek_retains_two_pass_review_and_text_client(self):
        self.reply = {"abstain": False, "category": "cat", "confidence": .99,
                      "visible_evidence": ["pointed ears"], "description": "A cat has pointed ears."}
        client = ReviewClient(provider="deepseek", validation_retries=0)
        with patch("bsr_cmd.category_consensus_review._image_data_uri", return_value="data:image/png;base64,TEST"):
            review = review_category(client, "image", "dog", PUBLIC_CATEGORIES["cifar10"], .85)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(review["confirmation"]["category"], "cat")
        self.assertEqual(self.calls[-1]["model"], "deepseek-v4.1-flash-1017")
        self.assertEqual(self.calls[-1]["extra_body"], {"enable_thinking": False})

    def test_deepseek_cache_cannot_reuse_qwen_mapping(self):
        self.reply = {"items": [{"sample_id": "0", "category": "ship", "confidence": .99}]}
        rows = [{"sample_id": 0, "raw_output": "A motorboat.", "true_label": "PRIVATE_LABEL"}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            cache = Path(tmp) / "mapping.json"
            qwen = ReviewClient(validation_retries=0)
            map_subject_categories(rows, [None], PUBLIC_CATEGORIES["cifar10"], qwen, cache, 1)
            deepseek = ReviewClient(provider="deepseek", validation_retries=0)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                map_subject_categories(rows, [None], PUBLIC_CATEGORIES["cifar10"], deepseek, cache, 1)
        self.assertNotIn("PRIVATE_LABEL", json.dumps(self.calls))

    def test_glm_text_and_attribute_requests(self):
        graph = ReviewClient(provider="glm", validation_retries=0)
        graph._call("Literal lexical rules.", "Frozen text.")
        self.assertEqual(self.calls[0]["messages"][1]["content"], "Frozen text.")
    def test_glm_retains_two_pass_review_and_validation(self):
        self.reply = {"abstain": False, "category": "cat", "confidence": .99,
                      "visible_evidence": ["pointed ears"], "description": "A cat has pointed ears."}
        client = ReviewClient(provider="glm", validation_retries=0)
        with patch("bsr_cmd.category_consensus_review._image_data_uri", return_value="data:image/png;base64,TEST"):
            review = review_category(client, "image", "dog", PUBLIC_CATEGORIES["cifar10"], .85)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(review["confirmation"]["category"], "cat")
        self.reply["category"] = "outside-taxonomy"
        with patch("bsr_cmd.category_consensus_review._image_data_uri", return_value="data:image/png;base64,TEST"):
            with self.assertRaisesRegex(ValueError, "invalid category observation"):
                review_category(client, "image", "dog", PUBLIC_CATEGORIES["cifar10"], .85)

    def test_glm_lexical_mapping_and_cache_identity(self):
        self.reply = {"items": [{"sample_id": "0", "category": "ship", "confidence": .99}]}
        client = ReviewClient(provider="glm", validation_retries=0)
        rows = [{"sample_id": 0, "raw_output": "A motorboat.", "true_label": "PRIVATE_LABEL"}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            cache = Path(tmp) / "mapping.json"
            first, _report = map_subject_categories(rows, [None], PUBLIC_CATEGORIES["cifar10"], client, cache, 1)
            self.assertEqual(first, ["ship"])
            self.assertEqual(self.calls[0]["model"], "glm-4.6v-flashx")
            self.assertNotIn("PRIVATE_LABEL", json.dumps(self.calls))
            qwen = ReviewClient(validation_retries=0)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                map_subject_categories(rows, [None], PUBLIC_CATEGORIES["cifar10"], qwen, cache, 1)

    def test_cli_default_qwen_and_explicit_glm(self):
        for flags, expected in (([], "qwen3.8-flash"), (["--provider", "glm"], "glm-4.6v-flashx"),
                                (["--provider", "deepseek"], "deepseek-v4.1-flash-1017")):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                root = Path(tmp)
                source = root / "g0.json"
                source.write_text(json.dumps({"dataset": "cifar10", "split": "train", "results": [
                    {"sample_id": 0, "raw_output": "A cat with pointed ears."},
                    {"sample_id": 1, "raw_output": "A cat with white paws."}]}), encoding="utf8")
                image = root / "image.png"
                from PIL import Image
                Image.new("RGB", (2, 2)).save(image)
                from ..common import digest
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps({"dataset": "cifar10", "split": "train", "source_json_sha256": digest(source),
                    "images": [{"sample_id": str(i), "path": image.name} for i in range(2)]}), encoding="utf8")
                features = root / "images.npz"
                np.savez(features, sample_ids=np.array(["0", "1"]), image_vectors=np.ones((2, 3), dtype=np.float32))
                output = root / "g1.json"
                args = ["c1", "--input-json", str(source), "--image-features", str(features), "--image-manifest", str(manifest),
                        "--output-json", str(output), "--category-query-fraction", "0", *flags]
                with patch.object(semantic_review, "ClipEncoder", FakeEncoder), \
                        patch.object(semantic_review, "ReviewClient", NoAPIClient), \
                        patch("bsr_cmd.semantic_taxonomy.ReviewClient", NoAPIClient), \
                        patch.object(sys, "argv", args):
                    semantic_review.main()
                result = json.loads(output.read_text(encoding="utf8"))
                self.assertEqual(result["research_provenance"]["qwen_model"], expected)
                self.assertEqual(result["research_provenance"]["review_config"]["anchor_weight"], .6)
                if not flags:
                    self.check_feature_pair(root, source, output, features)

    def check_feature_pair(self, root, source, output, images):
        from .. import features
        from ..feature_pairs import paired_packs

        for name, document, options in (("G0", source, []), ("G1", output, ["--c1-evidence"])):
            argv = ["features", "--input-json", str(document), "--image-features", str(images),
                    "--output", str(root / f"{name}.npz"), *options]
            with patch.object(features, "ClipEncoder", FakeEncoder), patch.object(sys, "argv", argv):
                features.main()
        packs = paired_packs(root / "G0.npz", root / "G1.npz")
        self.assertEqual(packs["G1"].metadata["c1_evidence"]["encoding_weight"], 0.6)
        self.assertEqual(packs["G1"].image.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
