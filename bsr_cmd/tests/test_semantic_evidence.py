import tempfile
import unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
from ..semantic_evidence import evidence_targets, encode_evidence
from ..category_consensus_review import PUBLIC_CATEGORIES, category_from_text
from ..common import FeaturePack, SCHEMA


class EvidenceTests(unittest.TestCase):
    def test_encoding_style_does_not_depend_on_sample_reliability(self):
        class Encoder:
            def texts(self, texts, **kwargs):
                return np.tile(np.array([[.6,.8]],dtype=np.float32),(len(texts),1))
        rows=[{'semantic_category':'cat'},{'semantic_category':'cat'}]
        scores=np.array([[.9,.1],[.1,.9]],dtype=np.float32)
        support=np.array([[.8,.2],[.2,.8]],dtype=np.float32)
        with patch('bsr_cmd.semantic_evidence.category_vectors',return_value=np.eye(2,dtype=np.float32)), patch('bsr_cmd.semantic_evidence.risk_scores',return_value=(None,scores,support)):
            text,_,_,reliability,_=encode_evidence(Encoder(),rows,['A cat.']*2,np.eye(2,dtype=np.float32),('cat','dog'))
        self.assertGreater(reliability[0],0)
        self.assertEqual(reliability[1],0)
        np.testing.assert_array_equal(text[0],text[1])
    def test_public_coarse_taxonomy_not_everyday_grouping(self):
        categories = PUBLIC_CATEGORIES['cifar20']
        self.assertEqual(len(categories), 20)
        for text, target in [('A mushroom with a tan cap.', 'fruit and vegetables'),
                             ('A spider with eight legs.', 'non-insect invertebrates'),
                             ('A train with dark wheels.', 'vehicles 1'),
                             ('A streetcar with windows.', 'vehicles 2')]:
            self.assertEqual(category_from_text(text, categories), target)
        self.assertIsNone(category_from_text('A goat with white fur.', categories))

    def test_evidence_rejects_unknown_and_two_source_conflict(self):
        p, r = evidence_targets([[.9, .2], [.9, .2], [.9, .2], [.49, .5]],
                                [[.8, .2], [.8, .2], [.8, .2], [.3, .7]],
                                [0, 1, -1, 0], [False, False, False, True])
        self.assertGreater(r[0], 0)
        self.assertEqual(r[1], 0)
        self.assertEqual(r[2], 0)
        self.assertGreater(r[3], 0)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue(np.isfinite(p).all())

    def test_invalid_evidence_fails(self):
        with self.assertRaises(ValueError):
            evidence_targets([[1, 0]], [[1, 0]], [2], [False])

    def test_evidence_contract_round_trip_and_old_pack(self):
        x = np.eye(2, dtype=np.float32)
        pack = FeaturePack(np.array([0, 1]), x, x, np.zeros((2,6,2)),
                           np.zeros((2,6), bool), np.zeros((2,6)), np.array([99,98]),
                           {'schema': SCHEMA}, c1_anchor_vectors=x,
                           c1_probabilities=x, c1_reliability=np.ones(2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'pack.npz'
            pack.save(path)
            loaded = FeaturePack.load(path)
            np.testing.assert_array_equal(loaded.c1_probabilities, x)
            np.testing.assert_array_equal(loaded.labels, [99,98])
            pack.c1_anchor_vectors = pack.c1_probabilities = pack.c1_reliability = None
            pack.save(Path(folder)/'old.npz')
            self.assertIsNone(FeaturePack.load(Path(folder)/'old.npz').c1_reliability)

    def test_encoding_is_invariant_to_sample_ground_truth(self):
        class Encoder:
            def texts(self, texts, **kwargs):
                return np.array([[1.,0.] if 'cat' in t else [0.,1.] for t in texts],dtype=np.float32)
        rows = [{'semantic_category': 'cat' if i < 32 else 'dog',
                 'true_label': 'PRIVATE', 'true_label_index': 123} for i in range(64)]
        descriptions = ['A cat.' if i < 32 else 'A dog.' for i in range(64)]
        image = Encoder().texts(descriptions)
        first = encode_evidence(Encoder(), rows, descriptions, image, ('cat','dog'))
        for row in rows:
            row['true_label'], row['true_label_index'] = 'CHANGED', -1
        second = encode_evidence(Encoder(), rows, descriptions, image, ('cat','dog'))
        for a,b in zip(first[:4],second[:4]):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(first[4]['active_samples'],64)

    def test_pairing_reorders_sample_evidence_but_not_category_anchors(self):
        from ..feature_pairs import paired_packs
        x = np.eye(2,dtype=np.float32)
        fields = dict(dataset='cifar10',split='test',clip_model='mock',
                      image_features_sha256='image',raw_observations_sha256='raw',text_source='test')
        def make(ids, vectors, labels, generation):
            return FeaturePack(np.array(ids),vectors,vectors,np.zeros((2,6,2)),
                np.zeros((2,6),bool),np.zeros((2,6)),np.array(labels),
                {'schema':SCHEMA,'generation':generation,**fields,'json_sha256':'source',
                 'generation_provenance':{'input_json_sha256':'source','image_features_sha256':'image',
                                          'method':'category_consensus_visual_review',
                                          'optimized_text_field':'aggregated_description'}})
        g0=make([0,1],x,[10,20],'G0')
        g1=make([1,0],x[::-1],[20,10],'G1')
        g1.c1_anchor_vectors=x
        g1.c1_probabilities=x[::-1]
        g1.c1_reliability=np.array([.4,.8])
        with tempfile.TemporaryDirectory() as folder:
            g0.save(Path(folder)/'g0.npz'); g1.save(Path(folder)/'g1.npz')
            result=paired_packs(Path(folder)/'g0.npz',Path(folder)/'g1.npz')['G1']
        np.testing.assert_array_equal(result.c1_probabilities,x)
        np.testing.assert_array_equal(result.c1_anchor_vectors,x)
        np.testing.assert_array_equal(result.c1_reliability,[.8,.4])


if __name__ == '__main__': unittest.main()
