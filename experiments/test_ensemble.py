import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.ensemble import (
    align_probabilities, configuration_id, decode_probabilities, discover_models,
    evaluate_spans, filter_telegram_footers, fuse_confidence, load_documents,
    load_partition, load_predictions,
    verify_metrics, vote_spans, write_submission,
)
from models.metrics import counts, decode, from_counts, normalize


class EnsembleLoadingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.shared = self.root / 'shared'
        self.shared.mkdir()
        self.documents = [
            dict(id='val:1', text='📍 Київ', spans=[[2, 6]], language='ua'),
            dict(id='val:2', text='Без географії', spans=[], language='ua'),
        ]
        self.shared_path = self.shared / 'development.jsonl'
        self.write_rows(self.shared_path, self.documents)
        self.span = dict(start=2, end=6, confidence=0.8)
        self.token = dict(start=2, end=6, probs=[0.2, 0.7, 0.1])
        self.rows = [
            dict(self.prediction(self.documents[0]), spans=[self.span], tokens=[self.token]),
            dict(self.prediction(self.documents[1]), tokens=[]),
        ]
        self.folder = self.write_model('bio_run', 'bio', self.rows)

    @staticmethod
    def prediction(doc):
        text_hash = hashlib.sha256(doc['text'].encode('utf-8')).hexdigest()
        return dict(id=doc['id'], text_sha256=text_hash, spans=[])

    @staticmethod
    def write_rows(path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

    def write_model(self, run, kind, rows, partition='development', **overrides):
        folder = self.root / run
        folder.mkdir(exist_ok=True)
        filename = 'test.csv' if partition == 'test' else f'{partition}.jsonl'
        shared_hash = hashlib.sha256((self.shared / filename).read_bytes()).hexdigest()
        decoder = 'bio' if kind == 'bio' else 'score_greedy_nonoverlap'
        metadata = dict(
            run_name=run, status='verified', type=kind,
            class_order=['O', 'B-LOC', 'I-LOC'] if kind == 'bio' else None,
            decoder=dict(threshold=0.5, algorithm=decoder),
            shared_sha256={filename: shared_hash}, counts={partition: len(rows)},
        )
        metadata.update(overrides)
        (folder / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        self.write_rows(folder / f'{partition}.jsonl', rows)
        return folder

    def load_bio(self):
        return load_predictions(self.root, 'bio_run', 'development')

    def test_valid_bio(self):
        self.assertEqual(load_documents(self.root, 'development'), self.documents)
        self.assertEqual(self.load_bio(), (self.documents, self.rows))

    def test_compact_loading_and_new_model_discovery(self):
        self.write_model('future_run', 'bio', self.rows)
        self.assertEqual(set(discover_models(self.root)), {'bio_run', 'future_run'})
        docs, predictions = load_predictions(self.root, 'future_run', 'development', include_raw=False)
        self.assertEqual(docs, self.documents)
        self.assertEqual(predictions, [{k: v for k, v in row.items() if k != 'tokens'}
                                       for row in self.rows])
        del self.token['probs']
        self.write_rows(self.root / 'future_run' / 'development.jsonl', self.rows)
        with self.assertRaisesRegex(ValueError, 'invalid BIO probabilities'):
            load_predictions(self.root, 'future_run', 'development', include_raw=False)

    def test_partition_keeps_raw_data_only_for_requested_models(self):
        rows = [dict(self.prediction(doc), candidate_spans=[]) for doc in self.documents]
        rows[0]['candidate_spans'].append(self.span)
        self.write_model('span_run', 'gliner', rows)
        models = discover_models(self.root)
        docs, loaded, hashes = load_partition(self.root, 'development', models, {'span_run'})
        self.assertEqual(docs, self.documents)
        self.assertEqual(set(hashes['predictions']), set(models))
        self.assertEqual(loaded['span_run'], rows)
        self.assertNotIn('tokens', loaded['bio_run'][0])

    def test_valid_gliner(self):
        rows = [
            dict(self.prediction(self.documents[0]), spans=[self.span], candidate_spans=[
                self.span, dict(start=0, end=6, confidence=0.2),
            ]),
            dict(self.prediction(self.documents[1]), candidate_spans=[]),
        ]
        self.write_model('span_run', 'gliner', rows)
        self.assertEqual(load_predictions(self.root, 'span_run', 'development'),
                         (self.documents, rows))

    def test_empty_predictions(self):
        self.rows[0]['spans'] = []
        self.write_rows(self.folder / 'development.jsonl', self.rows)
        _, rows = self.load_bio()
        self.assertEqual(rows[0]['spans'], [])
        self.assertEqual(rows[0]['tokens'], [self.token])
        self.assertEqual(rows[1]['spans'], [])
        self.assertEqual(rows[1]['tokens'], [])

    def test_duplicate_missing_and_unexpected_prediction_ids(self):
        for rows, error in (
            ([self.rows[0], self.rows[0]], 'duplicate ID'),
            ([self.rows[0]], 'missing IDs'),
            ([self.rows[0], dict(self.rows[1], id='unknown')], 'unexpected IDs'),
            ([self.rows[0], dict(self.rows[1], id='')], 'missing or invalid ID'),
        ):
            with self.subTest(error=error):
                self.write_rows(self.folder / 'development.jsonl', rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.load_bio()

    def test_duplicate_and_missing_document_ids(self):
        for docs, error in (
            ([self.documents[0], self.documents[0]], 'duplicate ID'),
            ([dict(text='Київ', spans=[])], 'missing or invalid ID'),
        ):
            with self.subTest(error=error):
                self.write_rows(self.shared_path, docs)
                with self.assertRaisesRegex(ValueError, error):
                    load_documents(self.root, 'development')

    def test_order_independence(self):
        self.write_rows(self.folder / 'development.jsonl', reversed(self.rows))
        self.assertEqual(self.load_bio(), (self.documents, self.rows))

    def test_incorrect_text_hash(self):
        self.rows[0]['text_sha256'] = self.rows[1]['text_sha256']
        self.write_rows(self.folder / 'development.jsonl', self.rows)
        with self.assertRaisesRegex(ValueError, 'incorrect text_sha256'):
            self.load_bio()

    def test_incorrect_shared_file_hash(self):
        self.documents[0]['spans'] = []
        self.write_rows(self.shared_path, self.documents)
        with self.assertRaisesRegex(ValueError, 'shared SHA-256 mismatch'):
            self.load_bio()

    def test_invalid_character_offsets(self):
        for start, end in [(-1, 6), (2, 7), (2, 2), (3, 2), (2.0, 6), (True, 6)]:
            with self.subTest(start=start, end=end):
                self.rows[0]['tokens'] = [dict(self.token, start=start, end=end)]
                self.write_rows(self.folder / 'development.jsonl', self.rows)
                with self.assertRaisesRegex(ValueError, 'invalid character offsets'):
                    self.load_bio()

    def test_invalid_probabilities(self):
        vectors = ([0.5, 0.5], [0.2, 0.7, 0.2], [float('nan'), 0, 0],
                   [float('inf'), 0, 0], [-0.1, 0.6, 0.5], [1.1, 0, 0], [True, 0, 0])
        for probs in vectors:
            with self.subTest(probs=probs):
                self.token['probs'] = probs
                self.write_rows(self.folder / 'development.jsonl', self.rows)
                with self.assertRaisesRegex(ValueError, 'invalid BIO probabilities'):
                    self.load_bio()

    def test_invalid_confidences(self):
        for confidence in (None, True, -0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(confidence=confidence):
                self.span['confidence'] = confidence
                self.write_rows(self.folder / 'development.jsonl', self.rows)
                with self.assertRaisesRegex(ValueError, 'invalid confidence'):
                    self.load_bio()
                rows = [dict(self.prediction(doc), candidate_spans=[]) for doc in self.documents]
                rows[0]['candidate_spans'].append(self.span)
                self.write_model('span_run', 'gliner', rows)
                with self.assertRaisesRegex(ValueError, 'invalid confidence in candidate_spans'):
                    load_predictions(self.root, 'span_run', 'development')

    def test_missing_required_fields(self):
        for field in ('id', 'text_sha256', 'spans', 'tokens'):
            with self.subTest(field=field):
                incomplete = self.rows[0].copy()
                del incomplete[field]
                self.write_rows(self.folder / 'development.jsonl', [incomplete, self.rows[1]])
                with self.assertRaisesRegex(ValueError, 'ID' if field == 'id' else field):
                    self.load_bio()

    def test_discovery_excludes_provisional_exports(self):
        self.write_model('provisional', 'bio', self.rows, status='metric_mismatch')
        self.assertEqual(list(discover_models(self.root)), ['bio_run'])
        with self.assertRaisesRegex(ValueError, 'verified export'):
            load_predictions(self.root, 'provisional', 'development')

    def test_incompatible_bio_class_order(self):
        self.write_model('bio_run', 'bio', self.rows, class_order=['B-LOC', 'I-LOC', 'O'])
        with self.assertRaisesRegex(ValueError, 'class_order'):
            self.load_bio()

    def test_test_csv_preserves_text_and_uses_string_ids(self):
        doc = dict(id='42', text='📍 Київ\r\nNA', spans=[])
        with (self.shared / 'test.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['text_id', 'text', 'locations'])
            writer.writerow([42, doc['text'], '[]'])
        rows = [dict(self.prediction(doc), tokens=[])]
        self.write_model('bio_run', 'bio', rows, partition='test')
        self.assertEqual(load_predictions(self.root, 'bio_run', 'test'), ([doc], rows))
        with self.assertRaisesRegex(ValueError, 'No labelled metrics'):
            verify_metrics(self.root, 'bio_run', 'test')

    def test_audit_is_unsupported(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported partition'):
            load_documents(self.root, 'audit')

    def test_verify_metrics_uses_competition_normalization(self):
        doc = dict(id='val:1', text='Київ м. Київ Київ!', spans=[[0, 4]])
        self.write_rows(self.shared_path, [doc])
        row = dict(self.prediction(doc), tokens=[], spans=[
            dict(start=5, end=12, confidence=0.8),
            dict(start=13, end=18, confidence=0.8),
        ])
        self.write_model('bio_run', 'bio', [row])
        local = counts(['Київ'], ['м. Київ', 'Київ!'], normalize)
        self.assertEqual(local, (1, 1, 0))
        expected = dict(from_counts(*local), exact_span_f1=0.0)
        result = self.folder / 'result.json'
        result.write_text(json.dumps(dict(metrics={'development': expected})), encoding='utf-8')
        self.assertEqual(verify_metrics(self.root, 'bio_run', 'development'), expected)
        expected['f1'] = 0.0
        result.write_text(json.dumps(dict(metrics={'development': expected})), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'f1 mismatch'):
            verify_metrics(self.root, 'bio_run', 'development')


class SpanVotingTests(unittest.TestCase):
    def setUp(self):
        self.text = 'Київ м. Київ Львів Одеса 123 Київ!'
        self.documents = [
            dict(id='first', text=self.text, spans=[]),
            dict(id='second', text='Без географії', spans=[]),
        ]
        self.kyiv = self.span('Київ')
        self.kyiv_prefixed = self.span('м. Київ')
        self.lviv = self.span('Львів')
        self.odesa = self.span('Одеса')

    def span(self, entity):
        start = self.text.index(entity)
        return dict(start=start, end=start + len(entity))

    def rows(self, *spans):
        return [dict(id='first', spans=list(spans)), dict(id='second', spans=[])]

    def test_union_and_intersection(self):
        models = [self.rows(self.kyiv, self.lviv), self.rows(self.kyiv_prefixed, self.odesa)]
        self.assertEqual(vote_spans(self.documents, models, 'union'),
                         self.rows(self.kyiv, self.lviv, self.odesa))
        self.assertEqual(vote_spans(self.documents, models, 'intersection'), self.rows(self.kyiv))

    def test_strict_majority_uses_all_models_in_denominator(self):
        models = [
            self.rows(self.kyiv, self.lviv), self.rows(self.kyiv_prefixed), self.rows(),
        ]
        self.assertEqual(vote_spans(self.documents, models), self.rows(self.kyiv))
        self.assertEqual(vote_spans(self.documents, [*models, self.rows()]), self.rows())

    def test_two_model_tie(self):
        models = [self.rows(self.kyiv), self.rows(self.lviv)]
        self.assertEqual(vote_spans(self.documents, models), self.rows())
        self.assertEqual(vote_spans(self.documents, models, 'weighted', weights=[1, 1]),
                         self.rows(self.kyiv, self.lviv))

    def test_weighted_threshold_and_empty_model_weight(self):
        empty = self.rows()
        models = [self.rows(self.kyiv), self.rows(self.lviv), empty]
        weights = [3, 1, 2]
        self.assertEqual(vote_spans(self.documents, models, 'weighted', weights=weights),
                         self.rows(self.kyiv))
        self.assertEqual(vote_spans(self.documents, models, 'weighted', weights=weights,
                                    threshold=0.6), empty)
        self.assertEqual(vote_spans(self.documents, models, 'weighted', weights=[1, 0, 0],
                                    threshold=1), self.rows(self.kyiv))

    def test_weighted_decimal_tie_is_inclusive(self):
        models = [self.rows(self.kyiv), self.rows(self.kyiv_prefixed), self.rows()]
        expected = self.rows(self.kyiv)
        self.assertEqual(vote_spans(self.documents, models, 'weighted', weights=[0.1, 0.2, 0.3]),
                         expected)
        self.assertEqual(vote_spans(self.documents, reversed(models), 'weighted',
                                    weights=[0.3, 0.2, 0.1]), expected)

    def test_duplicates_and_equivalent_surfaces_count_once_per_model(self):
        repeated = self.rows(self.kyiv, self.kyiv, self.kyiv_prefixed)
        self.assertEqual(vote_spans(self.documents, [repeated, self.rows(), self.rows()]),
                         self.rows())

    def test_representative_uses_boundary_agreement_then_length_then_start(self):
        second_mention = dict(start=self.kyiv_prefixed['end'] - 4, end=self.kyiv_prefixed['end'])
        repeated = self.rows(self.kyiv, self.kyiv, self.kyiv, second_mention)
        prefixed = self.rows(self.kyiv_prefixed)
        models = [repeated, prefixed, prefixed]
        self.assertEqual(vote_spans(self.documents, models), prefixed)
        self.assertEqual(vote_spans(self.documents, reversed(models)), prefixed)
        self.assertEqual(vote_spans(self.documents, [repeated, prefixed]),
                         self.rows(self.kyiv))

    def test_normalized_empty_string_is_still_an_entity_key(self):
        digits = self.span('123')
        self.assertEqual(normalize('123'), '')
        voted = vote_spans(self.documents, [self.rows(digits), self.rows()], 'union')
        self.assertEqual(voted, self.rows(digits))
        self.assertEqual(evaluate_spans(self.documents, voted)['fp'], 1)

    def test_empty_predictions_preserve_every_document(self):
        empty = self.rows()
        self.assertEqual(vote_spans(self.documents, [empty, empty]), empty)
        self.assertEqual(evaluate_spans(self.documents, empty)['f1'], 1.0)

    def test_single_model_preserves_distinct_mentions_and_metrics(self):
        self.documents[0]['spans'] = [[self.kyiv['start'], self.kyiv['end']],
                                      [self.kyiv_prefixed['start'], self.kyiv_prefixed['end']]]
        model = self.rows(self.kyiv_prefixed, self.kyiv, self.kyiv)
        expected = self.rows(self.kyiv, self.kyiv_prefixed)
        for method in ('union', 'intersection', 'majority', 'weighted'):
            with self.subTest(method=method):
                kwargs = {'weights': [1]} if method == 'weighted' else {}
                voted = vote_spans(self.documents, [model], method, **kwargs)
                self.assertEqual(voted, expected)
                self.assertEqual(evaluate_spans(self.documents, voted),
                                 evaluate_spans(self.documents, model))
                self.assertEqual(evaluate_spans(self.documents, voted)['exact_span_f1'], 1.0)

    def test_invalid_weights_and_thresholds(self):
        models = [self.rows(), self.rows()]
        for weights in (None, 1, [1], [1, -1], [0, 0], [1, True], [1, '2'],
                        [1, float('nan')], [1, float('inf')]):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, 'weight'):
                    vote_spans(self.documents, models, 'weighted', weights=weights)
        for threshold in (0, -0.1, 1.1, True, '0.5', float('nan'), float('inf')):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, 'threshold'):
                    vote_spans(self.documents, models, 'weighted', weights=[1, 1],
                               threshold=threshold)
        with self.assertRaisesRegex(ValueError, 'only to weighted'):
            vote_spans(self.documents, models, threshold=0.5)
        with self.assertRaisesRegex(ValueError, 'at least one model'):
            vote_spans(self.documents, [])

    def test_alignment_errors_are_detected(self):
        rows = self.rows(self.kyiv)
        for bad in (rows[::-1], rows[:1], [*rows, rows[0]]):
            with self.subTest(rows=bad):
                with self.assertRaises(ValueError):
                    vote_spans(self.documents, [bad])
                with self.assertRaises(ValueError):
                    evaluate_spans(self.documents, bad)

    def test_competition_and_exact_span_metrics(self):
        self.documents[0]['spans'] = [[self.kyiv['start'], self.kyiv['end']],
                                      [self.lviv['start'], self.lviv['end']]]
        rows = self.rows(self.kyiv_prefixed, self.lviv, self.span('Київ!'))
        metrics = evaluate_spans(self.documents, rows)
        self.assertEqual(metrics, dict(from_counts(2, 1, 0), exact_span_f1=0.4))

    def test_repeated_mentions_keep_competition_votes_and_recover_exact_spans(self):
        self.documents[0]['spans'] = [[0, 4], [8, 12]]
        second = dict(start=8, end=12)
        a = self.rows(self.kyiv, second)
        b = self.rows(self.kyiv_prefixed, self.kyiv, second)
        single = evaluate_spans(self.documents, vote_spans(self.documents, [a, b]))
        repeated = vote_spans(self.documents, [a, b], repeated_mentions=True)
        self.assertEqual(repeated, self.rows(self.kyiv, second))
        self.assertEqual(evaluate_spans(self.documents, repeated)['f1'], single['f1'])
        self.assertEqual(evaluate_spans(self.documents, repeated)['exact_span_f1'], 1.0)
        self.assertEqual(vote_spans(self.documents, [a, self.rows(self.kyiv_prefixed)],
                                    repeated_mentions=True), self.rows(self.kyiv))

    def test_confidence_fusion_mixed_boundaries_duplicates_and_mentions(self):
        # Both models find the second Kyiv with different boundaries.
        second = dict(start=8, end=12, confidence=1.0)
        bio = self.rows(dict(self.kyiv, confidence=1.0), second, second)
        gliner = [dict(id='first', candidate_spans=[
            dict(self.kyiv, confidence=1.0), dict(self.kyiv_prefixed, confidence=1.0),
        ]), dict(id='second', candidate_spans=[])]
        for models, types in (([bio, gliner], ['bio', 'gliner']),
                              ([gliner, bio], ['gliner', 'bio'])):
            with self.subTest(types=types):
                self.assertEqual(fuse_confidence(self.documents, models, types, [.8, .8],
                                                 threshold=.6),
                                 self.rows(self.kyiv, dict(start=8, end=12)))
        empty = self.rows()
        self.assertEqual(fuse_confidence(self.documents, [bio, empty], ['bio', 'bio'],
                                         [.8, .8], threshold=.6), empty)
        self.assertEqual(fuse_confidence(self.documents, [bio, empty], ['bio', 'bio'],
                                         [.8, .8], threshold=.6, weights=[2, 1]),
                         self.rows(self.kyiv, dict(start=8, end=12)))

    def test_confidence_overlap_ties_and_saved_cutoffs(self):
        longer = self.span('Київ м. Київ')
        a = self.rows(dict(longer, confidence=.8))
        b = self.rows(dict(self.kyiv, confidence=.8))
        self.assertEqual(fuse_confidence(self.documents, [a, b], ['bio'] * 2, [.8, .8],
                                         threshold=.25), self.rows(self.kyiv))
        self.assertEqual(fuse_confidence(self.documents, [a, b], ['bio'] * 2, [.8, .8],
                                         threshold=.26), self.rows())
        self.assertEqual(fuse_confidence(self.documents, [a, b], ['bio'] * 2, [.6, .8],
                                         threshold=.26), self.rows(longer))

    def test_submission_preserves_ids_entities_and_empty_rows(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'submission.csv'
            rows = self.rows(self.kyiv_prefixed, self.span('Київ!'))
            self.assertEqual(write_submission(path, self.documents, rows, expected_rows=2)['rows'], 2)
            with path.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ['text_id', 'locations'])
                self.assertEqual([(row['text_id'], json.loads(row['locations'])) for row in reader],
                                 [('first', ['м. Київ', 'Київ!']), ('second', [])])
            for misaligned in (rows[::-1], rows[:1], self.rows(dict(start=0, end=999))):
                with self.assertRaises(ValueError):
                    write_submission(path, self.documents, misaligned)
            with self.assertRaisesRegex(ValueError, 'row count'):
                write_submission(path, self.documents, rows, expected_rows=477)


class TelegramFooterTests(unittest.TestCase):
    def test_removes_only_the_footer_occurrence(self):
        body = 'Новини з Києва'
        text = body + '\n\nКиєва — ПРЯМА ТРАНСЛЯЦІЯ 👈\n\nКанал\n'
        first, second = text.index('Києва'), text.rindex('Києва')
        doc = dict(id='post', text=text)
        body_span = dict(start=first, end=first + 5, confidence=.9)
        footer_span = dict(start=second, end=second + 5, confidence=.8)
        row = dict(id='post', spans=[body_span, footer_span])
        self.assertEqual(filter_telegram_footers([doc], [row]), [dict(row, spans=[body_span])])
        self.assertEqual(row['spans'], [body_span, footer_span])

    def test_keeps_non_footer_and_crossing_spans(self):
        for text, end in (
            ('Київ — пряма трансляція\nНовина\nОпис', 4),
            ('Київ — пряма трансляція ' + 'текст ' * 20, 4),
            ('Київ — пряма трансляція\nХарків', 30),
            ('Київ https://example.com @channel', 4),
        ):
            with self.subTest(text=text):
                doc = dict(id='post', text=text)
                row = dict(id='post', spans=[dict(start=0, end=end)])
                self.assertEqual(filter_telegram_footers([doc], [row]), [row])


class ProbabilityAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.docs = [dict(id='doc', text='📍Київ\nЛьвів', spans=[])]
        self.begin = [0.1, 0.8, 0.1]
        self.inside = [0.1, 0.0, 0.9]

    @staticmethod
    def rows(*tokens):
        return [dict(id='doc', tokens=[dict(start=a, end=b, probs=p) for a, b, p in tokens])]

    def test_boundaries_bio_semantics_and_missing_coverage(self):
        first = self.rows((1, 5, self.begin), (6, 11, self.begin))
        second = self.rows((1, 3, self.begin), (3, 5, self.inside))
        result = align_probabilities(self.docs, [first, second])
        self.assertEqual([(a, b) for a, b, _ in result['doc']], [(1, 3), (3, 5), (6, 11)])
        for (_, _, actual), expected in zip(result['doc'], [self.begin, self.inside, self.begin]):
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        self.assertEqual(result, align_probabilities(self.docs, [second, first]))

    def test_overlap_counts_each_model_once(self):
        first = self.rows((1, 5, [0, 1, 0]), (2, 4, [1, 0, 0]))
        second = self.rows((2, 4, [1, 0, 0]))
        result = align_probabilities(self.docs, [first, second], weights=[1, 1])['doc']
        self.assertEqual(result, [(1, 2, [0, 1, 0]), (2, 4, [0.75, 0, 0.25]),
                                  (4, 5, [0, 0, 1])])

    def test_whitespace_is_a_line_safe_decoder_gap(self):
        first = self.rows((1, 11, self.begin))
        second = self.rows()
        merged = align_probabilities(self.docs, [first, second])
        self.assertEqual([(a, b) for a, b, _ in merged['doc']], [(1, 5), (6, 11)])
        self.assertEqual(decode_probabilities(self.docs, merged, threshold=.5, algorithm='line_safe'),
                         [dict(id='doc', spans=[dict(start=1, end=5), dict(start=6, end=11)])])

    def test_single_model_preserves_original_decoder_stream(self):
        tokens = [(1, 5, self.begin), (2, 5, self.inside), (5, 11, self.begin)]
        rows = self.rows(*tokens)
        merged = align_probabilities(self.docs, [rows])
        self.assertEqual(merged['doc'], tokens)
        for algorithm in ('bio', 'merge_adjacent', 'line_safe'):
            expected, _ = decode(self.docs[0]['text'], tokens, .5, algorithm)
            actual = decode_probabilities(self.docs, merged, threshold=.5, algorithm=algorithm)
            self.assertEqual([(s['start'], s['end']) for s in actual[0]['spans']], expected)

    def test_invalid_token_order_duplicate_offsets_and_gliner_input(self):
        token = (1, 5, self.begin)
        for rows in (self.rows(token, token), self.rows((6, 11, self.begin), token)):
            with self.assertRaisesRegex(ValueError, 'ordered and unique'):
                align_probabilities(self.docs, [rows])
        with self.assertRaisesRegex(ValueError, 'tokens'):
            align_probabilities(self.docs, [[dict(id='doc', candidate_spans=[])]])
        self.assertEqual(align_probabilities(self.docs, [self.rows(), self.rows()]), {'doc': []})

    def test_configuration_fingerprint(self):
        config = {'method': 'probability', 'models': ['a', 'b'], 'settings': {'threshold': 0.8}}
        self.assertEqual(configuration_id(config), configuration_id(dict(reversed(list(config.items())))))
        self.assertNotEqual(configuration_id(config), configuration_id(dict(config, models=['a', 'c'])))


if __name__ == '__main__':
    unittest.main()
