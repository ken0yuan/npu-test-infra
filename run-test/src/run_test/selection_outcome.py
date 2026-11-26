"""A terminal empty selection is a coverage disposition, never a test pass."""
from __future__ import annotations


def empty_selection_disposition(report):
    def decision(outcome, code, reason):
        return {'schema':'empty-selection/1','outcome':outcome,'reason_code':code,
                'reason':reason,'test_executed':False,'coverage':'unverified',
                'coverage_review_required':True}
    def review(code, reason):
        return decision('needs_review',code,reason)
    if (not isinstance(report,dict) or not isinstance(report.get('manifest'),list)
            or not isinstance(report.get('changed_files'),list) or not report['changed_files']
            or any(not isinstance(report.get(k),list) for k in ['p0','p1'])):
        return review('incomplete_selection_evidence','Missing or malformed selection evidence')
    if report['manifest']:
        return review('manifest_not_empty','Runnable cases exist; empty-selection filtering is forbidden')
    for key in ['analysis_gaps','unresolved_tests','manifest_skipped','deferred_tests','device_diagnostics']:
        if not isinstance(report.get(key,[]),list):
            return review('incomplete_selection_evidence','Malformed '+key)
    changed={item.get('path') for item in report['changed_files'] if isinstance(item,dict)}
    for gap in report.get('analysis_gaps',[]):
        reason=str(gap.get('reason','')).lower()
        if gap.get('path') in changed and any(x in reason for x in ['parse failed','discovery failed','timed out','timeout','cannot read','missing source']):
            return review('changed_source_analysis_failed','Changed source could not be analyzed')
    if report.get('unresolved_tests'):
        return review('unresolved_test_families','Candidate families were lost during discovery')
    skipped=report.get('manifest_skipped',[])
    if any(item.get('reason')!='gtest cases are not runnable on the test server; see ci_recommendations' for item in skipped):
        return review('manifest_conversion_failed','Candidate-to-manifest conversion needs repair')
    candidates=report['p0']+report['p1']+report.get('deferred_tests',[])
    if not candidates:
        return decision('filtered_out','no_executable_mapping',
                        'No executable test/caller mapping was resolved; retain coverage gaps for review')
    diagnostics={(item.get('path'),item.get('node')):item for item in report.get('device_diagnostics',[])}
    for item in candidates:
        if item.get('kind')=='gtest':continue
        nodes=item.get('test_nodes')
        if not isinstance(nodes,list) or not nodes:
            return review('invalid_candidate','Candidate has no valid source node')
        for node in nodes:
            evidence=diagnostics.get((item.get('path'),node))
            if not evidence or evidence.get('execution_devices') or not evidence.get('excluded_devices'):
                return review('missing_exclusion_evidence','A candidate lacks positive execution-policy exclusion evidence')
    return decision('filtered_out','unsupported_execution_target',
                    'All resolved candidates are excluded by the configured device/test-kind policy')
