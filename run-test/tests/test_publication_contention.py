"""Publication contention must not turn unchanged reports into failures."""
from copy import deepcopy
import json
import sqlite3

import pytest

from run_test import feishu_publish as fp, result_docs
from run_test.config import store_paths
from test_feishu_publish import FakeFeishu
from test_result_docs import row_for, item


@pytest.fixture
def publication(config, monkeypatch):
    config['reports'] = {'feishu': {'env_file': 'test-only.env'}}
    api = FakeFeishu()
    cfg = {'FEISHU_TEST_FOLDER_TOKEN': 'target', 'FEISHU_DOMAIN': 'https://tenant.feishu.cn'}
    model = result_docs.build_report(row_for([item()]))
    model['pr_number'] = 77
    model['title'] = 'PR#77'
    state = {'model': model}
    monkeypatch.setattr(fp, 'credentials', lambda _: cfg)
    monkeypatch.setattr(fp, 'Feishu', lambda _: api)
    monkeypatch.setattr(result_docs, 'load_report', lambda _, pr: deepcopy({**state['model'], 'pr_number': pr}))
    root = store_paths(config).data_root / 'feishu-publish'
    root.mkdir(parents=True)
    return state, api, root


def mutex(root):
    conn = sqlite3.connect(root / 'publish-lock.db', timeout=0)
    conn.execute('BEGIN IMMEDIATE')
    return conn


def test_published_current_report_skips_even_with_both_mutexes_held(config, publication, monkeypatch):
    _, api, root = publication
    first = fp.publish(config, 77)
    before = api.mutations
    publisher = mutex(root)
    renderer = sqlite3.connect(root.parent / 'reports/render-lock.db', timeout=0)
    renderer.execute('BEGIN IMMEDIATE')
    monkeypatch.setattr(result_docs, 'generate', lambda *a: pytest.fail('unchanged report must bypass rendering'))
    monkeypatch.setattr(fp, 'Feishu', lambda *a: pytest.fail('unchanged report must bypass API client'))
    try:
        again = fp.publish(config, 77)
    finally:
        renderer.close(); publisher.close()
    assert not again['changed'] and again['document_id'] == first['document_id']
    assert again['url'].endswith(first['document_id']) and api.mutations == before


def test_busy_new_publication_defers_without_render_or_journal_then_retries(config, publication, monkeypatch):
    _, api, root = publication
    with monkeypatch.context() as patch:
        patch.setattr(result_docs, 'generate', lambda *a: pytest.fail('busy publisher must defer before rendering'))
        owner = mutex(root)
        try:
            for _ in range(2):
                assert fp.publish(config, 77) == {'pr_number': 77, 'status': 'deferred',
                    'changed': False, 'reason': 'publication_lock_busy', 'retry': 'next_scan'}
        finally:
            owner.close()
    assert not api.mutations and not (root / 'target').exists()
    receipt = fp.publish(config, 77)
    mutations = api.mutations
    assert receipt['changed'] and receipt['verification']['content_verified']
    assert not fp.publish(config, 77)['changed'] and api.mutations == mutations


def test_changed_evidence_cannot_skip_using_stale_current_pointer(config, publication):
    state, api, root = publication
    old = fp.publish(config, 77)
    state['model']['title'] = 'PR#77 updated evidence'
    # current.json and the previous published journal still point at old data.
    owner = mutex(root)
    try:
        assert fp.publish(config, 77)['status'] == 'deferred'
    finally:
        owner.close()
    new = fp.publish(config, 77)
    assert new['changed'] and new['fingerprint'] != old['fingerprint']
    assert new['document_id'] != old['document_id']


def test_staging_is_not_treated_as_published(config, publication):
    state, api, root = publication
    api.fail_before = True
    with pytest.raises(fp.PublishError):
        fp.publish(config, 77)
    owner = mutex(root)
    try:
        assert fp.publish(config, 77)['status'] == 'deferred'
    finally:
        owner.close()
    receipt = fp.publish(config, 77)
    assert receipt['changed'] and receipt['verification']['content_verified']
    assert len(api.documents) == len(receipt['parts'])


def test_scan_separates_deferred_unchanged_and_real_errors(config, publication, monkeypatch):
    _, api, root = publication
    fp.publish(config, 77)
    db = sqlite3.connect(store_paths(config).pr_db)
    db.execute('CREATE TABLE pr_results (pr_number INTEGER)')
    db.executemany('INSERT INTO pr_results VALUES (?)', [(77,), (78,), (79,)])
    db.commit(); db.close()
    original = result_docs.load_report
    def load(cfg, pr):
        if pr == 79:
            raise sqlite3.OperationalError('database is locked')
        return original(cfg, pr)
    monkeypatch.setattr(result_docs, 'load_report', load)
    owner = mutex(root)
    try:
        result = fp.scan(config)
    finally:
        owner.close()
    assert result['published'] == 0 and result['unchanged'] == 1
    assert result['deferred'] == 1 and result['deferred_results'][0]['pr_number'] == 78
    # Lock errors while reading actual result data must remain visible errors.
    assert result['errors'] == [{'pr_number': 79, 'error': 'database is locked'}]


def test_receipt_is_checked_again_after_acquiring_mutex(config, publication, monkeypatch):
    state, api, root = publication
    pointer = {'pr_number': 77, 'fingerprint': result_docs.digest(result_docs.encoded(state['model']).encode())}
    original = fp._published_receipt
    calls = []
    def lookup(*args):
        calls.append(1)
        if len(calls) == 1:
            # Another publisher finishes after our first cache lookup.
            fp.Publisher(api, 'target', root, domain='https://tenant.feishu.cn').publish(pointer, result_docs.feishu_plan(state['model']))
            return None
        return original(*args)
    monkeypatch.setattr(fp, '_published_receipt', lookup)
    monkeypatch.setattr(result_docs, 'generate', lambda *a: pytest.fail('receipt completed by another publisher'))
    receipt = fp.publish(config, 77)
    assert len(calls) == 2 and not receipt['changed']


def test_invalid_published_receipt_is_not_silently_skipped(config, publication):
    _, _, root = publication
    receipt = fp.publish(config, 77)
    path = root / 'target/PR_77' / (receipt['fingerprint'] + '.json')
    journal = json.loads(path.read_text())
    journal['receipt']['fingerprint'] = 'wrong'
    path.write_text(json.dumps(journal))
    with pytest.raises(fp.PublishError, match='回执'):
        fp.publish(config, 77)


@pytest.mark.parametrize('message,deferred', [('database is locked', True),
    ('database table is locked: mutex', True), ('disk I/O error', False)])
def test_python310_lock_detection_does_not_hide_other_errors(config, publication, monkeypatch, message, deferred):
    class Connection:
        def execute(self, sql): raise sqlite3.OperationalError(message)
        def close(self): pass
    monkeypatch.setattr(fp.sqlite3, 'connect', lambda *a, **kw: Connection())
    if deferred:
        assert fp.publish(config, 77)['status'] == 'deferred'
    else:
        with pytest.raises(sqlite3.OperationalError, match='disk I/O'):
            fp.publish(config, 77)
