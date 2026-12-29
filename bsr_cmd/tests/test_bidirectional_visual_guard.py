"""Server-only synthetic checks; never send real images or call an API."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from .. import bidirectional_visual_guard as flow
from .. import independent_visual_guard as ivg
from ..common import INTRINSIC, SCHEMA, digest
from ..review_artifacts import atomic_json
from ..visual_review_support import BudgetedCache

CATEGORIES = flow.PUBLIC_CATEGORIES['cifar10']


def observation(category='frog', confidence=.95):
    return dict(abstain=False, category=category, confidence=confidence,
                description=f'A {category} with a broad head and folded legs.',
                visible_evidence=['broad head', 'folded legs'],
                counter_evidence=['No visible canine muzzle.'])


def checks(category='frog'):
    counts = [0] * len(CATEGORIES); counts[CATEGORIES.index(category)] = 15
    return [dict(view=view, fold=fold, counts=counts.copy(), total=15)
            for view in ('original', 'mirror') for fold in (0, 1)]


def candidate():
    return dict(sample_id='2', index=2, original='dog', challenger='frog', checks=checks())


def fixture(directory):
    root = Path(directory); output = root / 'output'; output.mkdir()
    n = 123; ids = np.arange(n).astype(str); anchors = np.eye(10, dtype=np.float32)
    names = ['dog', 'dog', 'dog'] + ['frog'] * 60 + ['dog'] * 60
    current = names.copy(); current[0] = 'cat'; current[1] = 'frog'
    image = anchors[[5, 6, 6] + [6] * 60 + [5] * 60]
    text = anchors[[CATEGORIES.index(c) for c in current]]
    rows = []
    for i in range(n):
        accepted = i in (0, 1)
        rows.append(dict(sample_id=str(i), semantic_category=current[i], predicted_category=current[i],
            raw_output=f'A {names[i]}.', intrinsic_description=f'A {current[i]}.',
            aggregated_description=f'A {current[i]}.', true_label_index=0,
            category_review=dict(selected=i < 3, accepted=accepted, original_category=names[i],
                reason='two_pass_category_correction' if accepted else 'uncertain_observation' if i == 2 else 'not_selected')))
    document = dict(dataset='cifar10', split='train', generation='G1', results=rows,
        visual_review_summary=dict(selected=3, accepted=2),
        research_provenance=dict(method='category_consensus_visual_review', semantic_anchor_weight=.6,
                                 input_json_sha256='base', optimized_text_field='aggregated_description'))
    pre_json = root / 'pre.json'; atomic_json(pre_json, document)
    metadata = dict(schema=SCHEMA, generation='G1', dataset='cifar10', split='train', clip_model='ViT-B/32',
                    json_sha256=digest(pre_json), generation_provenance=document['research_provenance'])
    payload = dict(sample_ids=ids, image_vectors=image, text_vectors=text,
        attribute_vectors=np.zeros((n, 6, 10), dtype=np.float32), attribute_mask=np.zeros((n, 6), dtype=bool),
        attribute_support=np.zeros((n, 6), dtype=np.float32), label_indices=np.arange(n) % 10,
        metadata=np.asarray(json.dumps(metadata)), dimensions=np.asarray(INTRINSIC),
        c1_anchor_vectors=anchors, c1_probabilities=anchors[[CATEGORIES.index(c) for c in current]],
        c1_reliability=np.ones(n, dtype=np.float32))
    source = root / 'pre.npz'; np.savez_compressed(source, **payload)
    g0_path = root / 'g0.npz'
    g0_payload = {k: v for k, v in payload.items() if not k.startswith('c1_')}
    g0_payload.update(text_vectors=anchors[[CATEGORIES.index(c) for c in names]],
                      metadata=np.asarray(json.dumps(dict(metadata, generation='G0', json_sha256='base'))))
    np.savez_compressed(g0_path, **g0_payload)
    picture = root / 'image.png'; Image.new('RGB', (32, 32), 'green').save(picture)
    manifest = root / 'manifest.json'
    atomic_json(manifest, dict(dataset='cifar10', split='train', source_json_sha256='base',
        images=[dict(sample_id=str(i), path='image.png') for i in range(n)]))
    model = root / 'model'; model.mkdir()
    for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
        (model / name).write_text('{}')
    args = SimpleNamespace(output_dir=output, pre_g1_features=source, pre_g1_json=pre_json,
        g0_features=g0_path, image_manifest=manifest, model_dir=model, config=None,
        device='cpu', batch_size=32, workers=2, max_requests=4)
    with patch.object(flow.importlib.metadata, "version", return_value="fixture"):
        context = flow.load_context(args, flow.BidirectionalConfig())
    return context, args, image


def synthetic_extract(model_dir, entries, ids, selected, output, device, batch_size, signature, image):
    mirrors = image[selected].copy(); selected_ids = ids[selected]
    with (output / 'dino_features.npz').open('wb') as stream:
        np.savez_compressed(stream, image=image, flipped=mirrors, flip_ids=selected_ids, sample_ids=ids,
                            metadata=np.asarray(json.dumps(dict(signature=signature))))
    return image.copy(), mirrors, selected_ids


class FakeEncoder:
    context_length = 77
    def __init__(self, *args): pass
    def token_count(self, text): return 5
    def texts(self, texts, **kwargs): return np.eye(10, dtype=np.float32)[[6] * len(texts)]


class BidirectionalTests(unittest.TestCase):
    def setUp(self): self.config = flow.BidirectionalConfig()

    def test_defaults_match_original_ivg(self):
        original = ivg.VisualGuardConfig()
        for name in ('neighbors_per_fold', 'radius_neighbors', 'minimum_votes', 'minimum_support', 'pairwise_probability'):
            self.assertEqual(getattr(self.config, name), getattr(original, name))
        for kw in (dict(model_confirmation_confidence=float('nan')), dict(minimum_support=.5),
                   dict(attempts_per_stage=0), dict(model='other'), dict(radius_neighbors=1)):
            with self.subTest(kw=kw), self.assertRaises(ValueError): flow.BidirectionalConfig(**kw).validate()

    def test_original_weak_evidence_keeps_proposal(self):
        state = dict(sample_id='0', original='dog', current='frog', accepted=True)
        weak = checks('cat'); weak[2]['counts'] = [0] * 10; weak[2]['total'] = 0
        self.assertEqual(flow.original_decision(state, weak, CATEGORIES, self.config)['action'], 'retain_proposal')

    def test_original_stable_opposition_restores_g0_not_third_category(self):
        state = dict(sample_id='0', original='dog', current='frog', accepted=True)
        decision = flow.original_decision(state, checks('cat'), CATEGORIES, self.config)
        self.assertEqual(decision['action'], 'revert'); self.assertEqual(decision['final_category'], 'dog')
        self.assertTrue(decision['third_category_not_auto_assigned'])

    def test_two_abstentions_accept_visual_support_without_claiming_model_confirmation(self):
        result = flow.supplement_decision(candidate(), [dict(abstain=True)] * 2, CATEGORIES, self.config)
        self.assertEqual(result['action'], 'supplement'); self.assertFalse(result['model_confirmed'])
        self.assertEqual(result['description'], 'A frog.')

    def test_model_confirmation_supplies_description(self):
        result = flow.supplement_decision(candidate(), [observation(), dict(abstain=True)], CATEGORIES, self.config)
        self.assertTrue(result['model_confirmed']); self.assertEqual(result['description'], observation()['description'])
        low = flow.supplement_decision(candidate(), [observation(confidence=.8)] * 2, CATEGORIES, self.config)
        self.assertFalse(low['model_confirmed']); self.assertEqual(low['action'], 'supplement')

    def test_explicit_model_opposition_uses_neighbor_nomination_and_category_template(self):
        for category in ('dog', 'cat'):
            for confidence in (.1, .95):
                result = flow.supplement_decision(candidate(), [observation(category, confidence), dict(abstain=True)], CATEGORIES, self.config)
                self.assertEqual(result['action'], 'supplement')
                self.assertEqual(result['reason'], 'neighbor_overrides_explicit_model_opposition')
                self.assertFalse(result['model_confirmed']); self.assertEqual(result['description'], 'A frog.')

    def test_known_early_stop_is_distinct_from_missing_or_failed_request(self):
        row = dict(candidate(), second_not_requested_after_opposition=True)
        result = flow.supplement_decision(row, [observation('dog'), None], CATEGORIES, self.config)
        self.assertEqual(result['action'], 'supplement')
        for other in (candidate(), dict(candidate(), second_not_requested_after_opposition=False)):
            self.assertEqual(flow.supplement_decision(other, [observation('dog'), None], CATEGORIES, self.config)['action'], 'keep_original')
        self.assertEqual(flow.supplement_decision(row, [dict(abstain=True), None], CATEGORIES, self.config)['action'], 'keep_original')

    def test_missing_failed_refused_and_invalid_are_never_model_abstentions(self):
        for reads in ([dict(abstain=True), None], [None, None],
                      [dict(abstain=True, request_refused=True), dict(abstain=True)],
                      [dict(abstain=True, request_failed=True), dict(abstain=True)],
                      [dict(abstain='yes'), dict(abstain=True)]):
            with self.subTest(reads=reads):
                self.assertEqual(flow.supplement_decision(candidate(), reads, CATEGORIES, self.config)['action'], 'keep_original')

    def test_four_distinct_checks_and_all_thresholds_are_required(self):
        row = candidate(); row['checks'][3] = copy.deepcopy(row['checks'][0])
        with self.assertRaises(ValueError): flow.supplement_decision(row, [dict(abstain=True)] * 2, CATEGORIES, self.config)
        for count in (0, 4, 7):
            row = candidate(); row['checks'][0]['counts'][6] = count
            row['checks'][0]['counts'][5] = 15-count
            self.assertEqual(flow.supplement_decision(row, [dict(abstain=True)] * 2, CATEGORIES, self.config)['action'], 'keep_original')
        row = candidate(); row['checks'][0]['counts'][6] = float('nan')
        with self.assertRaises(ValueError): flow.supplement_decision(row, [dict(abstain=True)] * 2, CATEGORIES, self.config)

    def test_reference_folds_and_four_way_opposition(self):
        n = 123; ids = np.arange(n).astype(str)
        names = ['dog'] * 3 + ['frog'] * 60 + ['dog'] * 60
        image = np.eye(10, dtype=np.float32)[[5, 6, 6] + [6] * 60 + [5] * 60]
        reviewed = np.arange(n) < 3
        current = names.copy(); current[0] = 'cat'; current[1] = 'frog'
        classes, folds = ivg.reference_folds(ids, names, CATEGORIES, reviewed)
        np.testing.assert_array_equal(folds[reviewed], -1)
        for fold in (0, 1):
            self.assertEqual(np.count_nonzero(folds == fold), 60)
        for i in (0, 1):
            records = flow.four_counts(image, image[i], i, classes, folds, self.config, CATEGORIES)
            state = dict(sample_id=str(i), original=names[i], current=current[i], accepted=True)
            result = flow.original_decision(state, records, CATEGORIES, self.config)
            self.assertEqual(result['action'], 'revert' if i == 0 else 'retain_proposal')
            self.assertEqual(len(records), 4)
            for record in records:
                self.assertEqual(record['total'], 15)
                self.assertEqual(record['counts'], [15 if k == 5 + i else 0 for k in range(10)])

    def test_truth_and_raw_description_do_not_enter_state(self):
        row = dict(sample_id='0', semantic_category='dog', true_label_index=6, raw_output='untrusted text',
            category_review=dict(selected=True, accepted=False, original_category='dog', reason='uncertain_observation'))
        before = flow.sample_state(row, CATEGORIES)
        row.update(true_label_index=0, raw_output='another text', true_label='cat')
        self.assertEqual(before, flow.sample_state(row, CATEGORIES))
        self.assertNotIn('true_label_index', before)

    def test_taxonomies_are_dataset_specific(self):
        for dataset, categories in flow.PUBLIC_CATEGORIES.items():
            counts = [0] * len(categories); counts[1] = 15
            records = [dict(view=v, fold=f, counts=counts.copy(), total=15) for v in ('original', 'mirror') for f in (0, 1)]
            self.assertEqual(flow.stable_counterevidence(records, categories[0], categories, self.config)['challenger'], categories[1])

    def test_prompt_is_blind_to_votes_and_swaps_category_order(self):
        row = dict(candidate(), true_label='frog', votes='secret_votes')
        first = flow.comparison_prompt(row, CATEGORIES, False); second = flow.comparison_prompt(row, CATEGORIES, True)
        self.assertIn('["dog", "frog"]', first); self.assertIn('["frog", "dog"]', second)
        self.assertNotIn('secret_votes', first + second); self.assertNotIn('true_label', first + second)

    def test_output_cannot_overwrite_input_parent_or_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root / 'input'; path.mkdir(); source = path / 'a'; source.write_text('frozen')
            for out in (root, path):
                with self.assertRaises(ValueError): flow.independent_output(out, [source])
    def test_output_cannot_overwrite_input_via_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'input'
            path.mkdir()
            source = path / 'a'
            source.write_text('frozen')
            link = root / 'link'
            try:
                link.symlink_to(path, target_is_directory=True)
            except OSError as exc:
                if getattr(exc, 'winerror', None) == 1314:
                    self.skipTest('Windows did not grant symbolic-link privileges')
                raise
            with self.assertRaises(ValueError):
                flow.independent_output(link, [source])

    def test_request_budget_and_failed_second_view_block_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = BudgetedCache(Path(directory) / 'cache.sqlite', 'synthetic', 1)
            client = SimpleNamespace(_call=lambda *a: dict(abstain=True))
            context = dict(entries=[{}, {}, dict(path='synthetic')], categories=CATEGORIES)
            with patch.object(flow, 'request_image', return_value='synthetic'):
                self.assertEqual(flow.review_one(candidate(), context, cache, client, self.config), 'budget_exhausted')
            self.assertEqual(cache.used(), 1); cache.close()

    def test_local_image_error_does_not_consume_physical_request_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = BudgetedCache(Path(directory) / 'cache.sqlite', 'synthetic', 4)
            with patch.object(flow, 'request_image', side_effect=ValueError('bad image')):
                result = flow.review_one(candidate(), dict(entries=[{}, {}, dict(path='bad')], categories=CATEGORIES),
                                         cache, SimpleNamespace(), self.config)
            self.assertEqual(result, 'local_image_failure'); self.assertEqual(cache.used(), 0); cache.close()

    def test_failed_attempts_are_bounded_and_not_reissued_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = BudgetedCache(Path(directory) / 'cache.sqlite', 'synthetic', 4)
            def fail(*args): raise TimeoutError('sensitive request text must never be persisted')
            client = SimpleNamespace(_call=fail)
            context = dict(entries=[{}, {}, dict(path='synthetic')], categories=CATEGORIES)
            with patch.object(flow, 'request_image', return_value='synthetic'):
                for _ in range(2):
                    self.assertEqual(flow.review_one(candidate(), context, cache, client, self.config), 'failed_after_bounded_attempts')
            self.assertEqual(cache.used(), 2)
            details = str(cache.db.execute('SELECT detail FROM failures').fetchall())
            self.assertNotIn('sensitive request text', details); cache.close()

    def test_provider_refusal_and_explicit_opposition_stop_second_request(self):
        class Refusal(Exception): status_code = 400
        for response in ('refusal', 'opposition'):
            with tempfile.TemporaryDirectory() as directory:
                cache = BudgetedCache(Path(directory) / 'cache.sqlite', 'synthetic', 4)
                def call(*args):
                    if response == 'refusal': raise Refusal()
                    return observation('dog')
                context = dict(entries=[{}, {}, dict(path='synthetic')], categories=CATEGORIES)
                with patch.object(flow, 'request_image', return_value='synthetic'):
                    result = flow.review_one(candidate(), context, cache, SimpleNamespace(_call=call), self.config)
                self.assertEqual(result, 'provider_refused' if response == 'refusal' else 'explicit_model_opposition')
                self.assertEqual(cache.used(), 1); self.assertIsNone(cache.get('2', flow.STAGES[1])); cache.close()

    def test_incomplete_budget_blocks_build_and_keeps_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            context, args, image = fixture(directory); args.max_requests = 1
            flow.initialize(context, args.output_dir, self.config)
            with patch.object(flow, 'extract_features', side_effect=lambda *a: synthetic_extract(*a, image=image)):
                flow.prepare(context, args, self.config)
            with patch('bsr_cmd.vlm_client.ReviewClient',
                       return_value=SimpleNamespace(_call=lambda *a: dict(abstain=True))), \
                    patch.object(flow, 'request_image', return_value='synthetic'):
                with self.assertRaises(RuntimeError): flow.review(context, args, self.config)
            with self.assertRaises(ValueError): flow.build(context, args, self.config)
            self.assertFalse((args.output_dir / 'G1_features.npz').exists())
            self.assertEqual(json.loads((args.output_dir / 'review_state.json').read_text())['status'], 'incomplete')
            flow.protected_unchanged(context)

    def test_empty_plan_build_without_review_or_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            context, args, image = fixture(directory)
            image[2] = image[0]
            flow.initialize(context, args.output_dir, self.config)
            with patch.object(flow, "extract_features", side_effect=lambda *a: synthetic_extract(*a, image=image)):
                flow.prepare(context, args, self.config)
            plan = flow.load_plan(context, args.output_dir)
            self.assertEqual(plan["candidates"], [])
            tokenizer = SimpleNamespace(SimpleTokenizer=lambda: SimpleNamespace(encode=str.split))
            with patch.dict("sys.modules", {"clip.simple_tokenizer": tokenizer}), \
                    patch("bsr_cmd.vlm_client.ReviewClient", side_effect=AssertionError("unexpected API")):
                flow.build(context, args, self.config)
                flow.build(context, args, self.config)
            self.assertTrue((args.output_dir / "G1_features.npz").is_file())
            self.assertFalse((args.output_dir / "review_cache.sqlite").exists())

    def test_complete_prepare_review_build_with_mocked_models_and_read_only_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            context, args, image = fixture(directory)
            before = {p: digest(Path(p)) for p in context['protected']}
            flow.initialize(context, args.output_dir, self.config)
            def extract(*a): return synthetic_extract(*a, image=image)
            with patch.object(flow, 'extract_features', side_effect=extract):
                flow.prepare(context, args, self.config)
            plan = flow.load_plan(context, args.output_dir)
            self.assertEqual([c['sample_id'] for c in plan['candidates']], ['2'])
            self.assertEqual([d['action'] for d in plan['original_decisions']], ['revert', 'retain_proposal'])
            client = SimpleNamespace(_call=lambda *a: dict(abstain=True))
            with patch('bsr_cmd.vlm_client.ReviewClient', return_value=client), \
                    patch.object(flow, 'request_image', return_value='synthetic'):
                flow.review(context, args, self.config)
            tokenizer = SimpleNamespace(SimpleTokenizer=lambda: SimpleNamespace(encode=str.split))
            with patch('bsr_cmd.encoders.ClipEncoder', FakeEncoder), \
                    patch.dict("sys.modules", {"clip.simple_tokenizer": tokenizer}):
                flow.build(context, args, self.config)
            final = json.loads((args.output_dir / 'G1_descriptions.json').read_text())
            self.assertEqual([r['semantic_category'] for r in final['results'][:3]], ['dog', 'frog', 'frog'])
            self.assertEqual(final['visual_review_summary']['accepted'], 2)
            paired = flow.paired_packs(args.g0_features, args.output_dir / 'G1_features.npz')
            self.assertEqual(len(paired['G1'].sample_ids), len(image))
            with np.load(args.pre_g1_features) as pre, np.load(args.output_dir / 'G1_features.npz') as new:
                for key in pre.files:
                    if key not in ('metadata', 'text_vectors', 'c1_probabilities', 'c1_reliability'):
                        self.assertTrue(np.array_equal(pre[key], new[key]), key)
                keep = np.ones(len(image), dtype=bool); keep[[0, 2]] = False
                self.assertTrue(np.array_equal(pre['text_vectors'][keep], new['text_vectors'][keep]))
                self.assertTrue(np.array_equal(new['text_vectors'][0], np.eye(10, dtype=np.float32)[5]))
                self.assertTrue(np.array_equal(new['text_vectors'][2], np.eye(10, dtype=np.float32)[6]))
                self.assertTrue(np.allclose(new['c1_probabilities'].sum(1), 1))
            artifacts = {p.name: digest(p) for p in args.output_dir.iterdir() if p.is_file()}
            with patch.object(flow, 'extract_features', side_effect=AssertionError('resume must not extract')), \
                    patch('bsr_cmd.vlm_client.ReviewClient',
                          side_effect=AssertionError('resume must not instantiate API client')):
                flow.prepare(context, args, self.config); flow.review(context, args, self.config); flow.build(context, args, self.config)
            self.assertEqual(artifacts, {p.name: digest(p) for p in args.output_dir.iterdir() if p.is_file()})
            self.assertEqual(before, {p: digest(Path(p)) for p in before})
            (args.output_dir / 'G1_features.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError): flow.build(context, args, self.config)

    def test_pre_ivg_contract_rejects_already_guarded_input(self):
        with tempfile.TemporaryDirectory() as directory:
            context, args, _ = fixture(directory)
            document = copy.deepcopy(context['document'])
            document['research_provenance']['algorithm'] = 'independent_visual_neighbor_guard_v1'
            atomic_json(args.pre_g1_json, document)
            with self.assertRaises(ValueError): flow.load_context(args, self.config)


if __name__ == '__main__': unittest.main()
