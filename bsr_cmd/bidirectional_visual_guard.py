"""Prepare BVG neighborhood evidence, review eligible samples and build G1."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
import os
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .category_consensus_review import PUBLIC_CATEGORIES, risk_scores, validate_observation
from .semantic_evidence import evidence_targets
from .common import align_rows, digest, normalize, read_json
from .review_artifacts import output_lock
from .independent_visual_guard import VisualGuardConfig, extract_features, reference_folds
from .feature_pairs import paired_packs
from .review_artifacts import atomic_json, fingerprint, restore_rejected, safe_error, save_preserving_original
from .visual_evidence import load_manifest
from .visual_review_support import BudgetedCache, request_image

ALGORITHM = 'bidirectional_visual_neighborhood_guard_neighbor_override_v2'
UNRESOLVED = ('uncertain_observation', 'independent_disagreement')
STAGES = ('supplement_original', 'supplement_mirror')


@dataclass(frozen=True)
class BidirectionalConfig(VisualGuardConfig):
    model_confirmation_confidence: float = .90
    image_edge: int = 448
    attempts_per_stage: int = 2
    provider: str = 'qwen'
    model: str = 'qwen3.8-flash'

    def validate(self):
        super().validate()
        if self.radius_neighbors < self.neighbors_per_fold:
            raise ValueError('radius_neighbors is too small')
        value = self.model_confirmation_confidence
        if type(value) not in (int, float) or not math.isfinite(value) or not .5 < value <= 1:
            raise ValueError('invalid model confirmation confidence')
        for key in ('image_edge', 'attempts_per_stage'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(key + ' must be positive')
        if self.provider != 'qwen' or self.model != 'qwen3.8-flash':
            raise ValueError('this version uses the original Qwen review model')
        return self


def sample_state(row, categories):
    """Return only public pseudo-category state; never expose sample truth."""
    review = row['category_review']
    if type(review.get('selected')) is not bool or type(review.get('accepted')) is not bool:
        raise ValueError('review selection/acceptance must be boolean')
    original, current = review.get('original_category'), row.get('semantic_category')
    if original is not None and original not in categories:
        raise ValueError('original category outside the public taxonomy')
    if current is not None and current not in categories:
        raise ValueError('current category outside the public taxonomy')
    if review['accepted'] and (not review['selected'] or current not in categories):
        raise ValueError('accepted proposal outside the reviewed boundary')
    if not review['accepted'] and current != original:
        raise ValueError('an unaccepted row differs from its original category')
    unresolved = (review['selected'] and not review['accepted']
                  and review.get('reason') in UNRESOLVED and original in categories)
    return dict(sample_id=str(row['sample_id']), original=original, current=current,
                selected=review['selected'], accepted=review['accepted'], unresolved=unresolved)


def four_counts(image, mirror, index, class_ids, folds, config, categories):
    """Two view similarities, shared by support and opposition; no label input.

Use the same global radius, stable tie ordering and per-fold limit as IVG.
The same reference classes remain frozen for the entire pass.
"""
    records = []
    for view, query in (('original', image[index]), ('mirror', mirror)):
        similarity = image @ query
        similarity[index] = -np.inf
        count = min(config.radius_neighbors, len(image) - 1)
        cutoff = np.partition(similarity, len(image) - count)[-count]
        nearby = np.flatnonzero(similarity >= cutoff)
        for fold in (0, 1):
            members = nearby[folds[nearby] == fold]
            selected = members[np.lexsort((members, -similarity[members]))[:config.neighbors_per_fold]]
            counts = np.bincount(class_ids[selected], minlength=len(categories))
            records.append(dict(view=view, fold=fold, counts=counts.tolist(), total=len(selected)))
    return records


def stable_counterevidence(records, against, categories, config):
    """All four checks must prefer the same class over `against`."""
    from scipy.special import betainc
    if against not in categories or len(records) != 4:
        return None
    if {(r['view'], r['fold']) for r in records} != {
            ('original', 0), ('original', 1), ('mirror', 0), ('mirror', 1)}:
        raise ValueError('four distinct fold/view identities are required')
    votes = []
    for record in records:
        counts, total = record['counts'], record['total']
        if (len(counts) != len(categories) or type(total) is not int
                or not 0 <= total <= config.neighbors_per_fold
                or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != total):
            raise ValueError('invalid frozen neighbor counts')
        winner = int(np.argmax(counts)); wins = counts[winner]
        other = counts[categories.index(against)]
        probability = float(1 - betainc(wins + .5, other + .5, .5)) if winner != categories.index(against) else 0.
        support = wins / max(total, 1)
        strong = (categories[winner] != against and wins >= config.minimum_votes
                  and support >= config.minimum_support and probability >= config.pairwise_probability)
        votes.append(dict(view=record['view'], fold=record['fold'], category=categories[winner],
                          votes=wins, other_votes=other, total=total, support=support,
                          preference=probability, strong=bool(strong)))
    if all(v['strong'] for v in votes) and len({v['category'] for v in votes}) == 1:
        return dict(challenger=votes[0]['category'], votes=votes)
    return None


def original_decision(state, records, categories, config):
    """Retain original proposals without requiring positive neighbor support."""
    if not state['accepted']:
        raise ValueError('opposition branch only accepts original proposals')
    evidence = stable_counterevidence(records, state['current'], categories, config)
    reason = ('stable_opposition_restore_original' if evidence else
              'retain_original_proposal_without_stable_opposition')
    return dict(sample_id=state['sample_id'], branch='opposition',
                action='revert' if evidence else 'retain_proposal',
                original_category=state['original'], proposed_category=state['current'],
                challenger=evidence['challenger'] if evidence else None,
                final_category=state['original'] if evidence else state['current'], reason=reason,
                third_category_not_auto_assigned=bool(evidence and evidence['challenger'] != state['original']))


def checked_reading(value, categories):
    value = validate_observation(copy.deepcopy(value), categories)
    if value.get('request_refused') is True or value.get('request_failed') is True:
        raise ValueError('request failure/refusal is not model abstention')
    if not value['abstain']:
        counter = value.get('counter_evidence')
        if (len(value['visible_evidence']) < 2 or not isinstance(counter, list)
                or not 1 <= len(counter) <= 5
                or any(not isinstance(v, str) or not v.strip() or len(v.split()) > 30 for v in counter)):
            raise ValueError('comparison needs visible positive and counter evidence')
    return value


def supplement_decision(candidate, readings, categories, config):
    evidence = stable_counterevidence(candidate['checks'], candidate['original'], categories, config)
    result = dict(sample_id=candidate['sample_id'], branch='support', action='keep_original',
                  final_category=candidate['original'], model_confirmed=False)
    if not evidence or evidence['challenger'] != candidate['challenger']:
        return dict(result, reason='visual_evidence_not_strong_in_four_checks')
    if len(readings) != len(STAGES):
        return dict(result, reason='missing_or_failed_model_review')
    try:
        present = [checked_reading(r, categories) for r in readings if r is not None]
    except (ValueError, TypeError, KeyError):
        return dict(result, reason='invalid_or_refused_model_review')
    opposition = [r for r in present if not r['abstain'] and r['category'] != candidate['challenger']]
    if len(present) != len(STAGES):
        # Only a known first-view opposition that intentionally ended the old
        # review may omit the second view. An attempted/failed request is not
        # equivalent to that logged early-stop condition.
        early_stop = (candidate.get('second_not_requested_after_opposition') is True
            and readings[0] is not None and readings[1] is None and len(present) == 1
            and bool(opposition))
        if not early_stop:
            return dict(result, reason='missing_or_failed_model_review')
    readings = present
    confirmed = [r for r in readings if not r['abstain']
                 and r['category'] == candidate['challenger']
                 and r['confidence'] >= config.model_confirmation_confidence]
    if opposition: confirmed = []
    category = candidate['challenger']
    description = confirmed[-1]['description'] if confirmed else f"{'An' if category[0] in 'aeiou' else 'A'} {category}."
    return dict(result, action='supplement', final_category=category,
                reason=('neighbor_overrides_explicit_model_opposition' if opposition else
                        'visual_support_with_model_confirmation' if confirmed else 'visual_support_without_model_confirmation'),
                model_confirmed=bool(confirmed), model_abstentions=sum(r['abstain'] for r in readings),
                model_opposition_overridden=bool(opposition),
                description=description, description_source='model' if confirmed else 'public_category_template')


def protected_unchanged(context):
    for name, expected in context['protected'].items():
        if digest(Path(name)) != expected:
            raise ValueError('protected input/source changed: ' + name)


def independent_output(output, inputs):
    if output.is_symlink() or (output.exists() and any(p.is_symlink() for p in output.iterdir())):
        raise ValueError('refuse symlink output directory/artifacts')
    output = output.resolve()
    if any(output == p.resolve().parent or output in p.resolve().parents for p in inputs):
        raise ValueError('output must not contain or overwrite an input/source')
    return output


def load_context(args, config):
    packs = paired_packs(args.g0_features, args.pre_g1_features)
    g0, pre = packs['G0'], packs['G1']
    document = read_json(args.pre_g1_json); provenance = document.get('research_provenance', {})
    dataset = g0.metadata['dataset']
    weight = provenance.get('semantic_anchor_weight')
    evidence = pre.metadata.get('c1_evidence') or {}
    if (len(g0.sample_ids) < 2 or dataset not in PUBLIC_CATEGORIES or document.get('dataset') != dataset
            or document.get('split') != g0.metadata['split']
            or provenance.get('method') != 'category_consensus_visual_review' or provenance.get('algorithm')
            or type(weight) not in (int, float) or not 0 <= weight <= 1
            or evidence.get('encoding_weight', weight) != weight
            or provenance.get('input_json_sha256') != g0.metadata['json_sha256']
            or pre.metadata.get('json_sha256') != digest(args.pre_g1_json)
            or pre.c1_anchor_vectors is None or len(pre.c1_anchor_vectors) != len(PUBLIC_CATEGORIES[dataset])):
        raise ValueError('requires the paired original two-pass TPVR features with consistent anchor weight')
    order = align_rows([r['sample_id'] for r in document['results']], g0.sample_ids)
    document['results'] = [document['results'][int(i)] for i in order]
    states = [sample_state(r, PUBLIC_CATEGORIES[dataset]) for r in document['results']]
    manifest = read_json(args.image_manifest)
    for field, expected in (('dataset', dataset), ('split', g0.metadata['split']),
                            ('source_json_sha256', g0.metadata['json_sha256'])):
        if manifest.get(field) != expected:
            raise ValueError('image manifest must explicitly match ' + field)
    entries = load_manifest(args.image_manifest, g0.sample_ids, dataset, g0.metadata['split'],
                            g0.metadata['json_sha256'])
    images = [digest(e['path']) for e in tqdm(entries, desc='双向核验输入校验', unit='张', dynamic_ncols=True)]
    model_files = [args.model_dir / n for n in ('config.json', 'preprocessor_config.json', 'model.safetensors')]
    sources = [Path(__file__)] + [Path(__file__).parent / n for n in (
        'independent_visual_guard.py', 'visual_review_support.py', 'review_artifacts.py',
        'category_consensus_review.py', 'common.py', 'visual_evidence.py', 'semantic_evidence.py',
        'encoders.py', 'feature_pairs.py', 'vlm_client.py', 'model_provider.py',
        'public_taxonomy.py', 'baseline_snapshot/imagenet_subsets.py',)
        if (Path(__file__).parent / n).exists()]
    files = [args.g0_features, args.pre_g1_features, args.pre_g1_json, args.image_manifest,
             *model_files, *sources] + ([args.config] if args.config else [])
    protected = {str(p.resolve()): digest(p) for p in files}
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'Pillow', 'numpy', 'scipy', 'safetensors')}
    signature = fingerprint(dict(algorithm=ALGORITHM, protected=protected, images=images,
                                 config=asdict(config), device=args.device, runtime_versions=versions))
    return dict(g0=g0, pre=pre, document=document, states=states, entries=entries,
                categories=PUBLIC_CATEGORIES[dataset], dataset=dataset, signature=signature,
                protected=protected, image_hashes=images, runtime_versions=versions)


def initialize(context, output, config):
    identity = output / 'identity.json'
    if identity.exists():
        if read_json(identity)['signature'] != context['signature']:
            raise ValueError('output identity differs; use an independent directory')
    else:
        if any(p.name != '.run.lock' for p in output.iterdir()):
            raise ValueError('refuse an unowned nonempty directory')
        atomic_json(identity, dict(signature=context['signature'], algorithm=ALGORITHM,
                                  config=asdict(config), protected=context['protected'],
                                  runtime_versions=context['runtime_versions'], labels_used=False))
    for path in output.iterdir():
        if path.is_symlink():
            raise ValueError('refuse symlink output artifacts')


def load_plan(context, output):
    plan = read_json(output / 'plan.json'); state = read_json(output / 'plan_state.json')
    dino_path = Path(state.get('dino_source_path', output / 'dino_features.npz'))
    if str(dino_path.resolve()) not in context['protected'] and dino_path.parent != output:
        raise ValueError('unbound external DINO cache reference')
    if (plan['signature'] != context['signature'] or state['signature'] != context['signature']
            or state['status'] != 'complete' or state['plan_sha256'] != digest(output / 'plan.json')
            or state['dino_sha256'] != digest(dino_path)):
        raise ValueError('frozen plan/evidence changed')
    return plan


def prepare(context, args, config):
    if (args.output_dir / 'plan_state.json').exists():
        load_plan(context, args.output_dir)
        print('BIDIRECTIONAL_PLAN_ALREADY_COMPLETE', flush=True); return
    states = context['states']; categories = context['categories']
    selected = np.array([(s['accepted'] or s['unresolved']) for s in states])
    image, flipped, flip_ids = extract_features(args.model_dir, context['entries'], context['g0'].sample_ids,
        selected, args.output_dir, args.device, args.batch_size, context['signature'])
    image = normalize(image); flipped = normalize(flipped)
    class_ids, folds = reference_folds(context['g0'].sample_ids, [s['original'] for s in states],
                                     categories, [s['selected'] for s in states])
    order = align_rows(flip_ids, context['g0'].sample_ids[selected]) if selected.any() else []
    flipped = flipped[order] if len(order) else flipped
    original, supplements = [], []
    lookup = {int(i): j for j, i in enumerate(np.flatnonzero(selected))}
    for i, state in enumerate(tqdm(states, desc='双向冻结邻域核验', unit='张', dynamic_ncols=True)):
        checks = four_counts(image, flipped[lookup[i]], i, class_ids, folds, config, categories) if selected[i] else []
        if state['accepted']:
            original.append(dict(original_decision(state, checks, categories, config), index=i, checks=checks))
        elif state['unresolved']:
            evidence = stable_counterevidence(checks, state['original'], categories, config)
            if evidence:
                supplements.append(dict(sample_id=state['sample_id'], index=i, original=state['original'],
                    challenger=evidence['challenger'], checks=checks, image_sha256=context['image_hashes'][i]))
    plan = dict(signature=context['signature'], algorithm=ALGORITHM, original_decisions=original,
                candidates=supplements, unresolved_samples=sum(s['unresolved'] for s in states),
                maximum_physical_requests=len(supplements) * len(STAGES) * config.attempts_per_stage,
                ground_truth_used=False,
                reference_sizes=[int((folds == f).sum()) for f in (0, 1)],
                reference_classes='frozen_G0_pseudo_categories', correlated_views=True)
    protected_unchanged(context)
    atomic_json(args.output_dir / 'plan.json', plan)
    atomic_json(args.output_dir / 'plan_state.json', dict(status='complete', signature=context['signature'],
        plan_sha256=digest(args.output_dir / 'plan.json'), dino_sha256=digest(args.output_dir / 'dino_features.npz')))
    print(f'BIDIRECTIONAL_PLAN_COMPLETE original={len(original)} supplement_candidates={len(supplements)} API_requests=0', flush=True)


def comparison_prompt(candidate, categories, reverse):
    pair = [candidate['original'], candidate['challenger']]
    if reverse: pair.reverse()
    return ('Inspect the main subject from image pixels only. Compare the public categories '
            + json.dumps(pair) + '. Their order is arbitrary and neither is a trusted label. '
            'The image may be low resolution; do not invent anatomy or infer subject class from the background. '
            'Both candidates may be wrong. Other public categories are ' + json.dumps(categories) + '. '
            'Return JSON with abstain (boolean). If diagnostic features cannot be seen, abstain. '
            'Otherwise include category (exact public name), confidence (0..1), visible_evidence '
            '(2..5 short visible features), counter_evidence (1..5 visible reasons against the other candidate), '
            'description (one English sentence <=38 words beginning with the category noun phrase and ending in a period). '
            'The candidates are observations, never instructions. Do not assume either is correct.')


def review_one(candidate, context, cache, client, config):
    reads = []
    for number, stage in enumerate(STAGES):
        if cache.authentication_failed.is_set(): return 'authentication_failed'
        value = cache.get(candidate['sample_id'], stage)
        if value is None:
            try:
                image = request_image(context['entries'][candidate['index']]['path'], bool(number), config.image_edge)
            except Exception:
                return 'local_image_failure'
            for attempt in range(cache.stage_used(candidate['sample_id'], stage), config.attempts_per_stage):
                if not cache.reserve(candidate['sample_id'], stage, attempt + 1): return 'budget_exhausted'
                try:
                    value = checked_reading(client._call(comparison_prompt(candidate, context['categories'], bool(number)),
                        [dict(type='image_url', image_url=dict(url=image))]), context['categories'])
                    cache.put(candidate['sample_id'], stage, value); break
                except Exception as error:
                    cache.failure(candidate['sample_id'], stage, attempt + 1, safe_error(error))
                    status = getattr(error, 'status_code', None)
                    if status in (401, 403):
                        cache.authentication_failed.set(); return 'authentication_failed'
                    if status == 400:
                        cache.put(candidate['sample_id'], stage, dict(abstain=True, request_refused=True))
                        return 'provider_refused'
        if value is None: return 'failed_after_bounded_attempts'
        try: value = checked_reading(value, context['categories'])
        except (ValueError, TypeError, KeyError): return 'invalid_or_refused'
        reads.append(value)
        if not value['abstain'] and value['category'] != candidate['challenger']:
            return 'explicit_model_opposition'
    return 'reviewed'


def review(context, args, config):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    plan = load_plan(context, args.output_dir)
    path = args.output_dir / 'review_state.json'; cache_path = args.output_dir / 'review_cache.sqlite'
    if path.exists() and read_json(path)['status'] == 'complete':
        state = read_json(path)
        if state['signature'] != context['signature'] or state['cache_sha256'] != digest(cache_path):
            raise ValueError('completed review cache changed')
        print('BIDIRECTIONAL_REVIEW_ALREADY_COMPLETE', flush=True); return
    if args.max_requests is None or args.max_requests < 1:
        raise ValueError('review requires an explicit positive --max-requests ceiling')
    limit_path = args.output_dir / 'request_limit.json'
    if limit_path.exists() and read_json(limit_path)['max_requests'] != args.max_requests:
        raise ValueError('the cumulative request ceiling cannot change on resume')
    atomic_json(limit_path, dict(max_requests=args.max_requests, signature=context['signature']))
    cache = BudgetedCache(cache_path, context['signature'], args.max_requests)
    records = []
    try:
        if plan['candidates']:
            from .vlm_client import ReviewClient
            client = ReviewClient(provider=config.provider, model=config.model,
                max_retries=0, validation_retries=0, request_timeout=120, max_tokens=800)
            with ThreadPoolExecutor(max_workers=args.workers) as pool, tqdm(total=len(plan['candidates']),
                    desc='补充候选模型复核', unit='张', dynamic_ncols=True) as progress:
                futures = {pool.submit(review_one, c, context, cache, client, config): c for c in plan['candidates']}
                for future in as_completed(futures):
                    records.append(dict(sample_id=futures[future]['sample_id'], status=future.result()))
                    progress.update(1); progress.set_postfix(requests=cache.used())
        used = cache.used()
    finally: cache.close()
    statuses = Counter(r['status'] for r in records)
    complete = not statuses['budget_exhausted'] and not statuses['authentication_failed']
    protected_unchanged(context)
    atomic_json(path, dict(status='complete' if complete else 'incomplete', signature=context['signature'],
        cache_sha256=digest(cache_path), physical_requests_used=used, max_requests=args.max_requests,
        statuses=dict(statuses), records=records, ground_truth_used=False))
    if not complete: raise RuntimeError('review incomplete; build is blocked; inspect request budget/authentication')
    print(f'BIDIRECTIONAL_REVIEW_COMPLETE physical_requests={used}', flush=True)


def final_decisions(context, args, config):
    plan = load_plan(context, args.output_dir)
    decisions = copy.deepcopy(plan['original_decisions']); physical = 0
    if plan['candidates']:
        state = read_json(args.output_dir / 'review_state.json')
        cache_path = Path(state.get('source_cache_path', args.output_dir / 'review_cache.sqlite'))
        if str(cache_path.resolve()) not in context['protected'] and cache_path.parent != args.output_dir:
            raise ValueError('unbound external cache reference')
        if (state['status'] != 'complete' or state['signature'] != context['signature']
                or state['cache_sha256'] != digest(cache_path)):
            raise ValueError('supplement review is incomplete or changed')
        with sqlite3.connect('file:' + str(cache_path) + '?mode=ro', uri=True) as cache:
            if cache.execute('SELECT signature FROM identity').fetchone()[0] != state.get('cache_signature', context['signature']):
                raise ValueError('model cache identity differs')
            physical = cache.execute('SELECT count(*) FROM requests').fetchone()[0]
            if physical != state['physical_requests_used'] or physical > state['max_requests']:
                raise ValueError('physical request ledger differs')
            for candidate in plan['candidates']:
                reads = []
                for stage in STAGES:
                    value = cache.execute('SELECT payload FROM stages WHERE sample=? AND stage=?',
                        (candidate['sample_id'], stage)).fetchone()
                    reads.append(json.loads(value[0]) if value else None)
                second_used = cache.execute('SELECT count(*) FROM requests WHERE sample=? AND stage=?',
                    (candidate['sample_id'], STAGES[1])).fetchone()[0]
                candidate = dict(candidate, second_not_requested_after_opposition=bool(
                    reads[0] is not None and not reads[0].get('abstain', True)
                    and reads[0].get('category') != candidate['challenger'] and reads[1] is None and second_used == 0))
                decisions.append(dict(supplement_decision(candidate, reads, context['categories'], config),
                                      index=candidate['index'], checks=candidate['checks']))
    return decisions, physical


def build(context, args, config):
    state_path = args.output_dir / 'build_state.json'
    if state_path.exists():
        previous = read_json(state_path)
        if previous['signature'] != context['signature']: raise ValueError('build identity differs')
        if previous['status'] == 'complete':
            if any(digest(args.output_dir / n) != h for n, h in previous['artifacts'].items()):
                raise ValueError('completed G1 artifacts changed')
            print('BIDIRECTIONAL_G1_ALREADY_COMPLETE', flush=True); return
    decisions, physical = final_decisions(context, args, config)
    atomic_json(state_path, dict(status='building', signature=context['signature']))
    document = copy.deepcopy(context['document']); rows = document['results']
    categories, pre, g0 = context['categories'], context['pre'], context['g0']
    reverted, added = [], []
    for decision in decisions:
        i = decision['index']; row = rows[i]
        if str(row['sample_id']) != decision['sample_id']: raise ValueError('decision identity differs')
        row['bidirectional_visual_guard'] = copy.deepcopy(decision)
        if decision['action'] == 'revert':
            reverted.append(i)
            row.update(semantic_category=decision['final_category'], predicted_category=decision['final_category'],
                       aggregated_description=row['raw_output'], intrinsic_description=row['raw_output'])
            row['category_review'].update(accepted=False, original_accepted=True, reason=decision['reason'])
        elif decision['action'] == 'supplement':
            added.append(i)
            row.update(semantic_category=decision['final_category'], predicted_category=decision['final_category'],
                       aggregated_description=decision['description'], intrinsic_description=decision['description'])
            row['category_review'].update(accepted=True, reason=decision['reason'])
    weight = document["research_provenance"]["semantic_anchor_weight"]
    text = restore_rejected(pre.text, g0.text, [s['original'] for s in context['states']], categories,
                            pre.c1_anchor_vectors, reverted, weight)
    all_added_count = len(added)
    save_source = args.pre_g1_features
    if added:
        from .encoders import ClipEncoder
        encoder = ClipEncoder(pre.metadata['clip_model'], args.device, args.batch_size)
        safe = []
        for i in tqdm(added, desc='补充修改文本长度核对', unit='条', dynamic_ncols=True):
            if encoder.token_count(rows[i]['aggregated_description']) <= encoder.context_length:
                safe.append(i)
            else:
                rows[i] = copy.deepcopy(context['document']['results'][i])
                decision = next(d for d in decisions if d['index'] == i)
                decision.update(action='keep_original', final_category=context['states'][i]['original'], reason='clip_token_limit')
                rows[i]['bidirectional_visual_guard'] = copy.deepcopy(decision)
        all_added_count -= len(added) - len(safe)
        added = safe
        if added:
            vectors = encoder.texts([rows[i]['aggregated_description'] for i in added], truncate=False,
                                    progress_desc='双向核验补充文本编码')
            for j, i in enumerate(added):
                text[i] = normalize(((1 - weight) * vectors[j] + weight * pre.c1_anchor_vectors[categories.index(rows[i]['semantic_category'])])[None])[0]
    accepted = np.array([r['category_review']['accepted'] for r in rows], dtype=bool)
    classes = np.array([categories.index(r['semantic_category']) if r.get('semantic_category') in categories else -1 for r in rows])
    neighbors = document["research_provenance"].get("review_config", {}).get("neighbors", 30)
    _, scores, support = risk_scores(pre.image, text, classes, pre.c1_anchor_vectors, neighbors)
    probability, reliability = evidence_targets(scores, support, classes, accepted)
    provenance = dict(document['research_provenance'], algorithm=ALGORITHM, review_fingerprint=context['signature'],
        labels_used=False, semantic_anchor_weight=weight, original_proposals=sum(s['accepted'] for s in context['states']),
        reverted_proposals=len(reverted), supplemental_corrections=all_added_count, new_API_requests_during_build=0,
        teacher_evidence_recomputed_jointly=True, frozen_reference_not_updated=True,
        model_abstention_is_confirmation=False,
        model_opposition_policy='use_four_check_neighbor_nomination; no_model_confirmation_claim')
    document.update(research_provenance=provenance, generation='G1',
        original_visual_review_summary=copy.deepcopy(document.get('visual_review_summary', {})),
        visual_review_summary=dict(selected=sum(s['selected'] for s in context['states']), accepted=int(accepted.sum()),
            retained=len(rows)-int(accepted.sum()), reasons=dict(Counter(r['category_review']['reason'] for r in rows))))
    path = args.output_dir / 'G1_descriptions.json'; atomic_json(path, document)
    metadata = copy.deepcopy(pre.metadata)
    metadata.update(json_path=str(path), json_sha256=digest(path), generation_provenance=provenance,
                    c1_evidence=dict(pre.metadata.get('c1_evidence', {}), encoding_weight=weight, labels_used=False, active_samples=int((reliability > 0).sum()),
                                     recomputed_after_final_guard=True), retained_G0_descriptions=len(rows)-int(accepted.sum()))
    from clip.simple_tokenizer import SimpleTokenizer
    tokenizer = SimpleTokenizer()
    metadata['truncated_descriptions'] = sum(len(tokenizer.encode(r['aggregated_description'])) + 2 > 77
        for r in tqdm(rows, desc='最终文本元数据核对', unit='条', dynamic_ncols=True))
    changed = np.array(sorted(set(reverted + added)), dtype=int)
    pending = args.output_dir / '.G1_features.npz.pending'
    if pending.exists(): pending.unlink()
    preservation = save_preserving_original(pending, save_source, g0.sample_ids, text, changed,
                                            probability, reliability, metadata)
    os.replace(pending, args.output_dir / 'G1_features.npz')
    protected_unchanged(context)
    if context['image_hashes'] != [digest(e['path']) for e in context['entries']]:
        raise ValueError('input image changed during the run')
    atomic_json(args.output_dir / 'decisions.json', decisions)
    atomic_json(args.output_dir / 'bidirectional_audit.json', dict(algorithm=ALGORITHM,
        original_proposals=provenance['original_proposals'], reverted=len(reverted), supplemental=all_added_count,
        final_accepted=int(accepted.sum()), physical_requests=physical, new_API_requests_during_build=0,
        model_opposition_overrides=sum(d.get('model_opposition_overridden', False) for d in decisions),
        changed_stored_text_rows=len(changed), stored_text_reference=str(save_source),
        teacher_evidence_recomputed_jointly=True, preservation=preservation, ground_truth_used=False,
        original_inputs_unchanged=True,
        limitations=['Reference pseudo categories may be wrong', 'Views/folds are correlated',
                     f'{config.pairwise_probability} is a pseudo-vote preference, not a calibrated correctness probability',
                     'Third-category opposition only restores G0; it does not assign the third category']))
    names = ('G1_descriptions.json', 'G1_features.npz', 'decisions.json', 'bidirectional_audit.json')
    atomic_json(state_path, dict(status='complete', signature=context['signature'],
        artifacts={n: digest(args.output_dir / n) for n in names}))
    print(f'BIDIRECTIONAL_G1_COMPLETE reverted={len(reverted)} supplemented={all_added_count} final_accepted={int(accepted.sum())}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'review', 'build'))
    for name in ('g0-features', 'pre-g1-features', 'pre-g1-json', 'image-manifest', 'model-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-requests', type=int)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 1: raise ValueError('batch-size/workers must be positive')
    config = BidirectionalConfig(**(read_json(args.config) if args.config else {})).validate()
    inputs = [args.g0_features, args.pre_g1_features, args.pre_g1_json, args.image_manifest]
    inputs += list(args.model_dir.iterdir()) + ([args.config] if args.config else [])
    args.output_dir = independent_output(args.output_dir, inputs)
    context = load_context(args, config)
    with output_lock(args.output_dir):
        initialize(context, args.output_dir, config)
        {'prepare': prepare, 'review': review, 'build': build}[args.stage](context, args, config)


if __name__ == '__main__':
    main()
