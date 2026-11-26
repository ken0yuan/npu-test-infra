import copy
import json
import queue as events

import pytest

from conftest import COMMIT_A, TF_A
from run_test.selection_outcome import empty_selection_disposition
from run_test.task_queue import QueueError
from run_test.selection_pool import SelectionPool
from run_test.task_staging import task_root


def plan():
    return {'pr_commit':COMMIT_A,'changed_files':[{'path':'torch/example.py'}],
            'p0':[],'p1':[],'manifest':[],'analysis_gaps':[],
            'missing_coverage':[{'source':'torch/example.py','symbol':'changed'}]}


def pending(store):
    t,_=store.register_candidate('obs://test/wheel','obs://test/source')
    store.register_identity_rule('fixture','rule','test')
    store.verify_identity(t.task_id,'fixture',{'pr_number':123,'pytorch_commit':COMMIT_A,'binding':'test'})
    return store.prefilter_outcome(t.task_id,True)


def test_no_mapping_filters_but_preserves_unverified_coverage():
    p=plan();before=copy.deepcopy(p);d=empty_selection_disposition(p)
    assert d['outcome']=='filtered_out' and d['reason_code']=='no_executable_mapping'
    assert d['coverage']=='unverified' and d['coverage_review_required'] and not d['test_executed']
    assert p==before


def test_explicit_cuda_exclusion_is_terminal_but_allowed_candidate_is_not():
    p=plan();p['p0']=[{'path':'test/test_x.py','test_nodes':['T.test_cuda']}]
    p['device_diagnostics']=[{'path':'test/test_x.py','node':'T.test_cuda','execution_devices':[],'excluded_devices':['cuda']}]
    assert empty_selection_disposition(p)['reason_code']=='unsupported_execution_target'
    p['device_diagnostics'][0]['execution_devices']=['cpu']
    assert empty_selection_disposition(p)['outcome']=='needs_review'


@pytest.mark.parametrize('field,value',[
    ('manifest',[{'test_function':TF_A,'device':'cpu'}]),
    ('analysis_gaps',[{'path':'torch/example.py','reason':'test catalog parse failed: syntax error'}]),
    ('unresolved_tests',[{'path':'test/test_x.py','reason':'discovery lost candidate'}]),
    ('manifest_skipped',[{'reason':'nested-class node exceeds the one-class manifest schema'}]),
    ('device_diagnostics',None),
])
def test_selection_failures_and_runnable_cases_are_never_filtered(field,value):
    p=plan();p[field]=value
    assert empty_selection_disposition(p)['outcome']=='needs_review'


def test_unrelated_catalog_error_is_preserved_without_blocking_empty_mapping():
    p=plan();p['analysis_gaps']=[{'path':'test/cpython/v3_13/test_example.py','reason':'test catalog parse failed'}]
    assert empty_selection_disposition(p)['outcome']=='filtered_out'
    assert p['analysis_gaps']


def test_queue_empty_filter_is_terminal_idempotent_and_has_no_test_result(queue):
    t=pending(queue);p=plan()
    done=queue.filter_empty_selection(t.task_id,p,'/plan.json')
    assert done.state=='filtered_out' and done.test_manifest is None
    assert done.analysis_output=='/plan.json' and 'coverage=unverified' in done.error_reason
    assert queue.filter_empty_selection(t.task_id,p,'/plan.json').history==done.history


def test_only_reviewed_legacy_empty_blocked_records_can_be_archived(queue):
    t=pending(queue)
    queue.mark_blocked(t.task_id,t.task_id+': selection needs review (no eligible test/caller); see test-plan.json')
    old=queue.get_task(t.task_id).history
    done=queue.filter_empty_selection(t.task_id,plan(),'/plan.json')
    assert done.state=='filtered_out' and done.history[:-1]==old
    other,_=queue.register_candidate('obs://test/other-wheel','obs://test/source')
    queue.mark_blocked(other.task_id,'restart during preparing; manual inspection required')
    with pytest.raises(QueueError):queue.filter_empty_selection(other.task_id,plan(),'/plan.json')
    assert queue.get_task(other.task_id).state=='blocked'


def test_commit_mismatch_cannot_change_state(queue):
    t=pending(queue);p=plan();p['pr_commit']='b'*40
    with pytest.raises(QueueError):queue.filter_empty_selection(t.task_id,p,'/plan.json')
    assert queue.get_task(t.task_id).state=='pending_analysis'


def test_filtered_selection_is_not_counted_as_selected_or_failed(config,queue):
    t=pending(queue);queue.filter_empty_selection(t.task_id,plan(),'/plan.json')
    root=task_root(config,t)/'source-staging';root.mkdir(parents=True);(root/'temporary').write_text('x')
    pool=SelectionPool.__new__(SelectionPool);pool.config=config;pool.store=queue
    pool.events=events.SimpleQueue();pool.last_prefilter={};pool.running={}
    pool._finish(t,0)
    report={'selected':[],'select_errors':[]};pool.collect(report)
    assert report['selected']==[] and report['select_errors']==[] and report['filtered']==[t.task_id]
    assert not root.exists()
