"""Offline checks for rejected requests, resume and partial-output protection."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

from .. import common
from ..baseline_snapshot import vision_model_dataset_descriptions as generator


class RequestError(Exception):
    def __init__(self, status=400, code="1301", nested=True):
        super().__init__("fake API failure")
        self.status_code = status
        detail = {"code": code, "message": "fake failure"}
        self.body = {"error": detail} if nested else detail


class FakeLoader:
    def __init__(self, dataset, batch_size, collate_fn, **kwargs):
        self.dataset, self.batch_size, self.collate_fn = dataset, batch_size, collate_fn

    def __iter__(self):
        for start in range(0, len(self.dataset), self.batch_size):
            yield self.collate_fn(self.dataset[start:start + self.batch_size])


class DescriptionFailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "descriptions.json"
        self.config = SimpleNamespace(
            DATASET="cifar10", SPLIT="train", NUM_SAMPLES=4,
            PROVIDER="glm", MODEL_NAME="glm-4.6v-flashx", API_BASE_URL="https://example.invalid",
            PROMPT="Describe visible shape.", TEMPERATURE=0.2, MAX_TOKENS=220,
            ENABLE_THINKING=False, MIN_IMAGE_EDGE=448, MAX_IMAGE_EDGE=1024,
            JPEG_QUALITY=90, MAX_RETRIES=4, RESUME=True, OUTPUT_FILE=str(self.path),
            CLASSES=["cat", "dog"], BATCH_SIZE=2, NUM_WORKERS=0,
            MAX_WORKERS=1, CHECKPOINT_INTERVAL=100,
        )
        self.dataset = [(index, index % 2) for index in range(4)]

    def run_generation(self, blocked=(), fatal=()):
        calls = []

        def describe(image):
            calls.append(image)
            if image in blocked:
                raise RequestError()
            if image in fatal:
                raise RequestError(status=503, code="server_failure")
            return f"Visible structure {image}."

        fake_data = ModuleType("torch.utils.data")
        fake_data.DataLoader = FakeLoader
        with patch.dict(sys.modules, {"torch.utils.data": fake_data}), \
                patch.object(generator, "VisionModelClient", return_value=SimpleNamespace(describe=describe)), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rows = generator.generate_descriptions(self.dataset, self.config)
        return rows, calls, json.loads(self.path.read_text(encoding="utf8"))

    def test_only_explicit_400_1301_is_rejection(self):
        self.assertTrue(generator.is_content_filter_error(RequestError()))
        self.assertTrue(generator.is_content_filter_error(RequestError(nested=False)))
        for error in [RequestError(500), RequestError(code="1302"), RuntimeError("400 1301")]:
            self.assertFalse(generator.is_content_filter_error(error))

    def test_rejection_is_not_retried(self):
        client = generator.VisionModelClient.__new__(generator.VisionModelClient)
        client.config = self.config
        create = unittest.mock.Mock(side_effect=RequestError())
        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.object(generator.time, "sleep") as sleep:
            with self.assertRaises(RequestError):
                client._request_description("data:image/png;base64,ZmFrZQ==", "Visible shape")
        self.assertEqual(create.call_count, 1)
        sleep.assert_not_called()

    def test_transient_failure_still_retries(self):
        client = generator.VisionModelClient.__new__(generator.VisionModelClient)
        client.config = self.config
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Visible shape."))])
        create = unittest.mock.Mock(side_effect=[RequestError(503, "server_failure"), response])
        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.object(generator.time, "sleep") as sleep:
            self.assertEqual(client._request_description("data:image/png;base64,ZmFrZQ==", "shape"), "Visible shape.")
        self.assertEqual(create.call_count, 2)
        sleep.assert_called_once()

    def test_rejection_continues_other_batches_without_renumbering(self):
        rows, calls, document = self.run_generation(blocked={1})
        self.assertEqual(sorted(calls), [0, 1, 2, 3])
        self.assertEqual([row["sample_id"] for row in rows], [0, 2, 3])
        self.assertEqual(document["generation_status"], "incomplete")
        self.assertEqual(document["expected_num_samples"], 4)
        self.assertEqual(document["num_samples"], 3)
        self.assertEqual(document["generation_failures"][0]["sample_id"], 1)
        self.assertEqual(document["generation_failures"][0]["error_code"], "1301")

    def test_resume_reuses_successes_and_clears_resolved_failure(self):
        original, _, _ = self.run_generation(blocked={1})
        _, calls, document = self.run_generation(blocked={1})
        self.assertEqual(calls, [1])
        self.assertEqual(document["generation_status"], "incomplete")
        rows, calls, document = self.run_generation()
        self.assertEqual(calls, [1])
        self.assertEqual(document["generation_status"], "complete")
        self.assertEqual(document["generation_failures"], [])
        self.assertEqual([rows[index] for index in (0, 2, 3)], original)

    def test_nonmoderation_failure_stops_and_saves(self):
        with self.assertRaisesRegex(RuntimeError, "样本 1"):
            self.run_generation(fatal={1})
        document = json.loads(self.path.read_text(encoding="utf8"))
        self.assertEqual([row["sample_id"] for row in document["results"]], [0])
        self.assertEqual(document["generation_failures"][0]["reason"], "request_failed")

    def test_partial_files_rejected_by_both_downstream_readers(self):
        self.run_generation(blocked={1})
        for reader in (common.qwen_records, common.records):
            with self.assertRaisesRegex(ValueError, "描述生成尚未完整"):
                reader(self.path)

    def test_complete_and_legacy_files_remain_accepted(self):
        _, _, document = self.run_generation()
        self.assertEqual(len(common.qwen_records(self.path)[1]), 4)
        for field in ("generation_status", "generation_failures", "expected_num_samples"):
            document.pop(field)
        self.path.write_text(json.dumps(document), encoding="utf8")
        self.assertEqual(len(common.qwen_records(self.path)[1]), 4)
        self.assertEqual(len(common.records(self.path, require_intrinsic=False)[1]), 4)

    def test_main_reports_nonzero_for_incomplete_output(self):
        for count, expected_code in ((3, 2), (4, 0)):
            rows = [{"raw_output": "Visible shape."}] * count
            with patch.object(generator, "VisionModelConfig", return_value=self.config), \
                    patch.object(generator, "load_dataset", return_value=self.dataset), \
                    patch.object(generator, "generate_descriptions", return_value=rows), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(generator.main(), expected_code)


if __name__ == "__main__":
    unittest.main()
