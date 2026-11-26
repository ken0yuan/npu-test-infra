"""Resumable Feishu publication: stage, verify, promote, archive old documents.

No credentials in receipts/errors. Unknown write outcomes are reconciled by
reading the remote state; a write is never blindly retried after a timeout.
"""
from __future__ import annotations

import json
from datetime import timedelta, timezone
from email.utils import parsedate_to_datetime
import os
from pathlib import Path
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from . import result_docs
from .config import store_paths


class PublishError(RuntimeError):
    pass


class UncertainWrite(PublishError):
    pass


def credentials(path):
    allowed = {'FEISHU_APP_ID', 'FEISHU_APP_SECRET', 'FEISHU_DOMAIN', 'FEISHU_TEST_FOLDER_TOKEN'}
    result = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        key, sep, value = line.strip().removeprefix('export ').partition('=')
        if sep and key.strip() in allowed:
            value = value.strip()
            if value[:1] in ('"', "'") and value[-1:] == value[:1]:
                value = value[1:-1]
            else:
                value = value.split(' #', 1)[0].rstrip()
            result[key.strip()] = value
    if any(not result.get(k) for k in allowed):
        raise PublishError('飞书专用认证配置不完整（未输出字段值）')
    domain = result['FEISHU_DOMAIN'].strip().rstrip('/')
    if not domain.startswith('https://'):
        domain = 'https://' + domain
    parsed = urllib.parse.urlsplit(domain)
    if parsed.scheme != 'https' or not (parsed.hostname or '').endswith('.feishu.cn') or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
        raise PublishError('FEISHU_DOMAIN 必须为飞书租户 HTTPS 域名')
    result['FEISHU_DOMAIN'] = domain
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise PublishError('飞书 API 意外重定向，已停止')


class Feishu:
    def __init__(self, cfg):
        self.cfg = cfg
        self.token = None
        self.expires = 0
        self.last_request = 0
        self.response_time_utc = None
        self.response_time_monotonic = None
        self.opener = urllib.request.build_opener(NoRedirect)

    def trusted_utc_now(self):
        """Use Feishu's HTTPS clock; a mis-set host clock must not choose a date."""
        if self.response_time_utc is None:
            raise PublishError('飞书 HTTPS 响应缺少有效 Date，无法确定北京时间上传日期；未使用服务器时间')
        elapsed = max(0, time.monotonic() - self.response_time_monotonic)
        return self.response_time_utc + timedelta(seconds=elapsed)

    def call(self, method, path, body=None, *, auth=True):
        if auth and time.monotonic() >= self.expires:
            data = self.call('POST', '/auth/v3/tenant_access_token/internal', {
                'app_id': self.cfg['FEISHU_APP_ID'], 'app_secret': self.cfg['FEISHU_APP_SECRET']}, auth=False)
            self.token = data['tenant_access_token']
            self.expires = time.monotonic() + data.get('expire', 7200) - 60
        for attempt in range(4):
            time.sleep(max(0, .4 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            headers = {'Content-Type': 'application/json; charset=utf-8'}
            if auth:
                headers['Authorization'] = 'Bearer ' + self.token
            req = urllib.request.Request('https://open.feishu.cn/open-apis' + path,
                data=None if body is None else json.dumps(body, ensure_ascii=False).encode(),
                method=method, headers=headers)
            try:
                with self.opener.open(req, timeout=40) as response:
                    self.response_time_utc = None
                    self.response_time_monotonic = time.monotonic()
                    try:
                        stamp = parsedate_to_datetime(response.headers.get('Date', ''))
                        if stamp.tzinfo is not None and stamp.utcoffset() is not None:
                            self.response_time_utc = stamp.astimezone(timezone.utc)
                    except (TypeError, ValueError, OverflowError):
                        pass
                    result = json.load(response)
            except urllib.error.HTTPError as error:
                if error.code == 429 and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                cls = UncertainWrite if method != 'GET' and error.code >= 500 else PublishError
                # Only an integer business code is safe to retain. Never log the
                # raw response, which may echo request content or credentials.
                code = None
                try:
                    value = json.loads(error.read(65536)).get('code')
                    if type(value) is int:
                        code = value
                except (ValueError, AttributeError, OSError):
                    pass
                detail = '' if code is None else f' code={code}'
                raise cls(f'飞书 HTTP {error.code}{detail}（响应体及认证头不写日志）') from None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                if method == 'GET' and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise UncertainWrite('飞书请求结果不确定，须读取远端状态核对') from None
            code = result.get('code', 0)
            if code == 99991400 and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            if code:
                raise PublishError(f'飞书业务错误 code={code}（原始响应不写日志）')
            return result.get('data', result)
        raise PublishError('飞书请求重试耗尽')

    def files(self, folder):
        return self._pages('/drive/v1/files', {'folder_token': folder, 'page_size': 200}, 'files', 'next_page_token')

    def blocks(self, doc):
        return self._pages(f'/docx/v1/documents/{doc}/blocks', {'page_size': 500}, 'items', 'page_token')

    def children(self, doc, parent):
        return self._pages(f'/docx/v1/documents/{doc}/blocks/{parent}/children', {'page_size': 500}, 'items', 'page_token')

    def _pages(self, path, params, field, cursor):
        found, seen = [], set()
        while True:
            data = self.call('GET', path + '?' + urllib.parse.urlencode(params))
            found.extend(data.get(field, []))
            if not data.get('has_more'):
                return found
            page = data.get(cursor)
            if not page or page in seen:
                raise PublishError('飞书分页游标异常')
            seen.add(page)
            params['page_token'] = page


def block_text(block):
    return ''.join(e.get('text_run', {}).get('content', '') for v in block.values()
                   if isinstance(v, dict) for e in v.get('elements', [])).replace('\r\n', '\n')


def shape(block):
    kind = block['block_type']
    if kind == 31:
        prop = block['table']['property']
        return kind, prop['row_size'], prop['column_size']
    field = {2: 'text', 5: 'heading3', 6: 'heading4', 14: 'code'}.get(kind)
    if field is None:
        return kind,
    value = block[field]
    style = value.get('style', {})
    links = [e.get('text_run', {}).get('text_element_style', {}).get('link', {}).get('url')
             for e in value.get('elements', [])]
    return kind, block_text(block), bool(style.get('folded', False)), tuple(x for x in links if x)


class Publisher:
    def __init__(self, client, folder, root, domain=""):
        self.api, self.folder, self.root = client, folder, Path(root)
        self.domain = domain
        self.state = {}
        self.path = None

    def save(self):
        result_docs._atomic(self.path, result_docs.encoded(self.state))

    def destination(self, pr):
        """Pin upload date before writes, including retries across Beijing midnight."""
        if not self.state.get('publication_started_at_utc'):
            # A read of the configured root obtains a fresh, trusted HTTP Date.
            self.api.files(self.folder)
            stamp = self.api.trusted_utc_now()
            if stamp.tzinfo is None or stamp.utcoffset() is None:
                raise PublishError('飞书上传时间缺少 UTC 时区，未使用服务器时间')
            stamp = stamp.astimezone(timezone.utc)
            self.state.update(publication_started_at_utc=stamp.isoformat(),
                              upload_date=stamp.astimezone(timezone(timedelta(hours=8))).date().isoformat(),
                              timezone='Asia/Shanghai')
            self.save()
        date_folder = self.unique_object('date_folder_token', self.folder,
                                         self.state['upload_date'], 'folder')
        return self.unique_object('destination_folder_token', date_folder, f'PR#{pr}', 'folder')

    def publication_metadata(self):
        return {key: self.state[key] for key in ('publication_started_at_utc', 'upload_date',
                'timezone', 'date_folder_token', 'destination_folder_token')}

    def unique_object(self, key, parent, name, kind):
        """A dedicated, deterministic folder enables recovery without duplicate creation."""
        if self.state.get(key):
            return self.state[key]
        found = [f for f in self.api.files(parent) if f['name'] == name and f['type'] == kind]
        if len(found) > 1:
            raise PublishError('发现重复的发布暂存对象，保留现场等待核对')
        if found:
            token = found[0]['token']
        else:
            if self.state.get(key + '_pending'):
                raise UncertainWrite('先前创建结果仍不确定，未重复创建；请核对暂存目录')
            self.state[key + '_pending'] = True
            self.save()
            try:
                if kind == 'folder':
                    data = self.api.call('POST', '/drive/v1/files/create_folder', {'name': name, 'folder_token': parent})
                    token = data['token']
                else:
                    data = self.api.call('POST', '/docx/v1/documents', {'title': name, 'folder_token': parent})
                    token = data['document']['document_id']
            except UncertainWrite:
                raise
            except PublishError:
                self.state.pop(key + '_pending', None)
                self.save()
                raise
        self.state[key] = token
        self.state.pop(key + '_pending', None)
        self.save()
        return token

    def append(self, key, doc, parent, blocks):
        steps = self.state.setdefault('steps', {})
        step = steps.get(key)
        if step and step.get('done'):
            return step['result']
        actual = self.api.children(doc, parent)
        if step:
            before = step['before']
            if [b['block_id'] for b in actual[:len(before)]] != before:
                raise PublishError('上传期间远端内容被修改，停止自动续写')
            added = actual[len(before):]
            if len(added) == len(blocks) and [shape(b) for b in added] == [shape(b) for b in blocks]:
                step.update(done=True, result=added)
                self.save()
                return added
            raise UncertainWrite('先前写入未能确认，未重复追加内容；保留暂存文档')
        step = steps[key] = {'before': [b['block_id'] for b in actual], 'client_token': str(uuid.uuid4())}
        self.save()
        path = f'/docx/v1/documents/{doc}/blocks/{parent}/children?' + urllib.parse.urlencode({'client_token': step['client_token']})
        try:
            data = self.api.call('POST', path, {'index': -1, 'children': blocks})
        except UncertainWrite:
            raise
        except PublishError:
            del steps[key]
            self.save()
            raise
        step.update(done=True, result=data['children'])
        self.save()
        return data['children']

    def verify(self, doc, plan):
        blocks = self.api.blocks(doc)
        lookup = {b['block_id']: b for b in blocks}
        root = lookup.get(doc)
        if root is None:
            raise PublishError('远端文档根块缺失')
        actual = [lookup[i] for i in root.get('children', [])]
        expected = [b for op in plan['operations'] for b in op['body']['children']]
        if [shape(b) for b in actual] != [shape(b) for b in expected]:
            raise PublishError('远端正文/折叠/链接回读与本地报告不一致')
        tables = [b for b in actual if b['block_type'] == 31]
        planned = [op for op in plan['operations'] if op['op'] == 'table']
        for table, op in zip(tables, planned):
            cells = table['table']['cells']
            if len(cells) != len(op['cell_children']):
                raise PublishError('远端表格单元格数不符')
            for cell, desired in zip(cells, op['cell_children']):
                content = [lookup[i] for i in lookup[cell].get('children', []) if block_text(lookup[i])]
                if [shape(b) for b in content] != [shape(b) for b in desired]:
                    raise PublishError('远端表格计数与报告不一致')
        return {'blocks': len(blocks), 'root_blocks': len(actual), 'tables': len(tables), 'content_verified': True}

    def move(self, key, doc, destination, *, source=None):
        # Moving is idempotent after checking membership, including ambiguous HTTP outcomes.
        previous_destination = self.state.get(key + '_destination')
        if self.state.get(key + '_pending') and previous_destination != destination:
            # A dated-layout upgrade must settle an old in-flight move first.
            previous_destination = previous_destination or (self.folder if key.startswith('promoted') else None)
            if previous_destination is None or not any(
                    f['token'] == doc for f in self.api.files(previous_destination)):
                raise UncertainWrite('先前移动的目标与当前目录不同且结果未确认，须先核对原移动结果')
            self.state.pop(key + '_pending', None)
            self.save()
        if any(f['token'] == doc for f in self.api.files(destination)):
            self.state[key] = True
            self.state.pop(key + '_pending', None)
            self.state[key + '_destination'] = destination
            self.save()
            return
        if self.state.get(key + '_pending'):
            task = self.state.get(key + '_task_id')
            if task:
                result = self.api.call('GET', '/drive/v1/files/task_check?' +
                                       urllib.parse.urlencode({'task_id': task}))
                self.state[key + '_task_status'] = result.get('status')
                self.save()
                if result.get('status') != 'fail':
                    raise UncertainWrite('先前移动任务尚未确认失败，等待目标目录对账')
            # Replaying a move of the SAME document to the SAME destination
            # cannot create another document. Require positive source evidence;
            # absence from the destination alone is not evidence of failure.
            if source is None or source == destination or not any(
                    f['token'] == doc for f in self.api.files(source)):
                raise UncertainWrite('先前移动仍未确认且源目录未找到原文档，保留现场')
            self.state[key + '_reconciled_retries'] = self.state.get(key + '_reconciled_retries', 0) + 1
            self.state.pop(key + '_task_id', None)
            self.state.pop(key + '_task_status', None)
            self.save()
        self.state[key + '_destination'] = destination
        self.state[key + '_pending'] = True
        self.save()
        try:
            data = self.api.call('POST', f'/drive/v1/files/{doc}/move', {'type': 'docx', 'folder_token': destination})
        except UncertainWrite:
            raise
        except PublishError:
            self.state.pop(key + '_pending', None)
            self.save()
            raise
        if data.get('task_id'):
            self.state[key + '_task_id'] = data['task_id']
            self.save()
        # File movement can be asynchronous. Membership, not HTTP 200, confirms completion.
        for _ in range(6):
            if any(f['token'] == doc for f in self.api.files(destination)):
                self.state[key] = True
                self.state.pop(key + '_pending', None)
                self.save()
                return
            time.sleep(1)
        raise UncertainWrite('移动请求已提交，等待远端目录确认')

    def publish(self, pointer, plan, *, still_current=lambda: True):
        if plan.get('parts'):
            return self._publish_parts(pointer, plan, still_current=still_current)
        return self._publish_single(pointer, plan, still_current=still_current)

    def _publish_parts(self, pointer, plan, *, still_current):
        """多文档发布（用户 2026-10-26：完整版本集）——先建全部篇并逐篇
        回读校验（shape 含全文与链接，零丢失），全部通过才晋升主篇、归档
        旧版本（含旧续篇）并记 published；失败/中断留在暂存可续传，
        未完成全篇对账的版本不记 published。"""
        pr, fingerprint = pointer['pr_number'], pointer['fingerprint']
        self.path = self.root / self.folder / f'PR_{pr}' / (fingerprint + '.json')
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding='utf-8'))
        else:
            self.state = {'pr_number': pr, 'fingerprint': fingerprint,
                          'folder': self.folder, 'status': 'staging'}
        # Existing published reports remain stable across renderer upgrades.
        if self.state.get('status') == 'published':
            return {**self.state['receipt'], 'changed': False}
        plan_hash = result_docs.digest(result_docs.encoded(plan).encode())
        if self.state.get('plan_hash') != plan_hash:
            publication = {key: value for key, value in self.state.items()
                           if key in ('publication_started_at_utc', 'upload_date', 'timezone',
                                      'date_folder_token', 'date_folder_token_pending',
                                      'destination_folder_token', 'destination_folder_token_pending')}
            if self.path.exists():
                previous = result_docs.digest(self.path.read_bytes())
                result_docs._atomic(self.path.with_name(self.path.stem + '.superseded-' + previous + '.json'),
                                    result_docs.encoded(self.state))
            self.state = {'pr_number': pr, 'fingerprint': fingerprint,
                          'folder': self.folder, 'status': 'staging',
                          'plan_schema': plan.get('schema'), 'plan_hash': plan_hash, **publication}
            self.save()
        destination = self.destination(pr)
        staging = self.unique_object('staging', self.folder, '报告上传暂存', 'folder')
        # Isolate changed schemas/settings from old remote content as well as receipts.
        version = self.unique_object('version_folder', staging,
                                     f'PR_{pr}_{fingerprint}_{plan_hash}', 'folder')
        parts = plan['parts']
        docs = [self.unique_object(f'part{p["part_index"]}-doc', version,
                                   plan['title'] + p['title_suffix'], 'docx')
                for p in parts]
        # 旧消费方/旧测试读取主篇 token 的兼容键（单篇回执同形）。
        self.state['document_id'] = docs[0]
        self.save()
        TRANSPORT_BATCH = 40  # 单请求块数上限（传输批量，非产品分块）
        expanded_lists = []
        for pi, part in enumerate(parts):
            doc = docs[pi]
            # 展开本篇操作：toc 占位替换为链接块；table 保持原 op。
            # 续篇带返回主篇/上一篇/下一篇导航（评审要求 backlink+prev/next）。
            expanded = []
            if pi > 0:
                nav = []
                if pi > 1:
                    nav.append(result_docs.text_block('text', '上一篇',
                                link=f'{self.domain}/docx/{docs[pi - 1]}'))
                nav.append(result_docs.text_block('text', '返回主篇',
                            link=f'{self.domain}/docx/{docs[0]}'))
                if pi + 1 < len(parts):
                    nav.append(result_docs.text_block('text', '下一篇',
                                link=f'{self.domain}/docx/{docs[pi + 1]}'))
                expanded.append({'op': 'append', 'parent': 'document',
                                 'body': {'index': -1, 'children': nav}})
            for operation in part['operations']:
                if operation['op'] == 'toc':
                    links = [result_docs.text_block('text', plan['title'] + p['title_suffix'] + '\n',
                                                    link=f'{self.domain}/docx/{docs[p["part_index"]]}')
                             for p in parts[1:]]
                    expanded.append({'op': 'append', 'parent': 'document',
                                     'body': {'index': -1,
                                              'children': [result_docs.text_block('heading4', '本报告分篇（续篇链接）', bold=True),
                                                           {'block_type': 2, 'text': {'elements': [
                                                               e for link in links for e in link['text']['elements']],
                                                               'style': {'align': 1}}}]}})
                else:
                    expanded.append(operation)
            # 40 块传输分片：稳定步 ID（断点续传幂等）；表格块随片上传，
            # 片响应后按返回 ID 回填单元格。
            flat = [(op, b) for op in expanded
                    for b in op.get('body', {}).get('children', [])]
            for k in range(0, len(flat), TRANSPORT_BATCH):
                chunk = flat[k:k + TRANSPORT_BATCH]
                created = self.append(f'part{pi}-chunk{k // TRANSPORT_BATCH}', doc, doc,
                                      [b for _, b in chunk])
                created_ids = [b['block_id'] for b in created]
                for (op, block), bid in zip(chunk, created_ids):
                    if op['op'] == 'table':
                        table = next((b for b in self.api.blocks(doc)
                                      if b['block_id'] == bid), None)
                        cells = (table or {}).get('table', {}).get('cells') or []
                        if len(cells) != len(op['cell_children']):
                            raise PublishError('建表返回单元格数量异常')
                        for j, (cell, children) in enumerate(zip(cells, op['cell_children'])):
                            for k2 in range(0, len(children), TRANSPORT_BATCH):
                                self.append(f'cell-{pi}-{k // TRANSPORT_BATCH}-{bid}-{j}-{k2}',
                                            doc, cell, children[k2:k2 + TRANSPORT_BATCH])
            expanded_lists.append(expanded)
        verifications = [self.verify(doc, {'operations': expanded_lists[pi]})
                         for part, doc, pi in zip(parts, docs, range(len(parts)))]
        if not still_current():
            raise PublishError('本地结果已更新；已验证的旧版本留在暂存，未替换当前文档')
        titles = {plan['title'] + p['title_suffix'] for p in parts}
        # 完整版本集：全部篇（主篇+续篇）进入目标目录——与历史
        # PR#194758/-1/-2 同层布局一致；逐一晋升后再归档旧版本。
        for pi, doc in enumerate(docs):
            self.move(f'promoted-{pi}', doc, destination, source=version)
        # 旧版本集 = 主篇名 + 主篇名-数字（历史续篇命名）——篇数变化
        # （多篇变单篇/续篇增减）时旧续篇一并归档。
        def _is_old_version(name):
            if name == plan['title']:
                return True
            if name.startswith(plan['title'] + '-'):
                return name[len(plan['title']) + 1:].isdigit()
            return False

        old_docs = [f for f in self.api.files(destination)
                    if f['type'] == 'docx' and _is_old_version(f['name'])
                    and f['token'] not in set(docs)]
        if old_docs:
            history = self.unique_object('history-' + destination, destination, '历史测试报告', 'folder')
            for old in old_docs:
                self.move('archived-' + old['token'], old['token'], history, source=destination)
        for suffix in [p['title_suffix'] for p in parts]:
            matches = [f for f in self.api.files(destination)
                       if f['type'] == 'docx' and f['name'] == plan['title'] + suffix]
            if len(matches) != 1 or matches[0]['token'] not in docs:
                raise PublishError('发布后目录对账未通过（篇级），未标记完成')
        receipt = {'pr_number': pr, 'document_id': docs[0], 'fingerprint': fingerprint,
                   'verification': verifications[0],
                   'parts': [{'part_index': p['part_index'], 'role': p['role'],
                              'title': plan['title'] + p['title_suffix'],
                              'document_id': doc, 'verification': v}
                             for p, doc, v in zip(parts, docs, verifications)],
                   'archived': [f['token'] for f in old_docs], 'changed': True,
                   **self.publication_metadata()}
        self.state.update(status='published', receipt=receipt)
        self.save()
        return receipt

    def _publish_single(self, pointer, plan, *, still_current):
        pr, fingerprint = pointer['pr_number'], pointer['fingerprint']
        self.path = self.root / self.folder / f'PR_{pr}' / (fingerprint + '.json')
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding='utf-8'))
        else:
            self.state = {'pr_number': pr, 'fingerprint': fingerprint, 'folder': self.folder, 'status': 'staging'}
            self.save()
        if self.state['status'] == 'published':
            return {**self.state['receipt'], 'changed': False}
        destination = self.destination(pr)
        staging = self.unique_object('staging', self.folder, '报告上传暂存', 'folder')
        version = self.unique_object('version_folder', staging, f'PR_{pr}_{fingerprint}', 'folder')
        doc = self.unique_object('document_id', version, plan['title'], 'docx')
        for i, operation in enumerate(plan['operations']):
            if operation['op'] not in ('append', 'table'):
                raise PublishError('未知报告发布操作')
            created = self.append(f'root-{i}', doc, doc, operation['body']['children'])
            if operation['op'] == 'table':
                table = created[0]
                cells = table.get('table', {}).get('cells')
                if not cells:
                    table = next(b for b in self.api.blocks(doc) if b['block_id'] == table['block_id'])
                    cells = table['table']['cells']
                if len(cells) != len(operation['cell_children']):
                    raise PublishError('建表返回单元格数量异常')
                for j, (cell, children) in enumerate(zip(cells, operation['cell_children'])):
                    self.append(f'cell-{i}-{j}', doc, cell, children)
        verification = self.verify(doc, plan)
        if not still_current():
            raise PublishError('本地结果已更新；已验证的旧版本留在暂存，未替换当前文档')
        old_docs = [f for f in self.api.files(destination) if f['type'] == 'docx' and f['name'] == plan['title'] and f['token'] != doc]
        # Keep old content until the complete replacement has been verified and promoted.
        self.move('promoted', doc, destination, source=version)
        if old_docs:
            history = self.unique_object('history-' + destination, destination, '历史测试报告', 'folder')
            for old in old_docs:
                self.move('archived-' + old['token'], old['token'], history, source=destination)
        matches = [f for f in self.api.files(destination) if f['type'] == 'docx' and f['name'] == plan['title']]
        if len(matches) != 1 or matches[0]['token'] != doc:
            raise PublishError('发布后目录对账未通过，未标记完成')
        receipt = {'pr_number': pr, 'document_id': doc, 'fingerprint': fingerprint,
                   'verification': verification, 'archived': [f['token'] for f in old_docs], 'changed': True,
                   **self.publication_metadata()}
        self.state.update(status='published', receipt=receipt)
        self.save()
        return receipt


def _published_receipt(config, cfg, root, pr):
    # Read the current evidence, not just current.json: the renderer may not
    # have caught up with a newly stored result. A completed publication needs
    # neither a renderer lock nor a publisher lock nor any network request.
    fingerprint = result_docs.digest(result_docs.encoded(result_docs.load_report(config, pr)).encode())
    path = root / cfg['FEISHU_TEST_FOLDER_TOKEN'] / f'PR_{pr}' / (fingerprint + '.json')
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if state.get('status') != 'published':
        return None
    receipt = state.get('receipt') or {}
    if (state.get('pr_number') != pr or state.get('fingerprint') != fingerprint
            or state.get('folder') != cfg['FEISHU_TEST_FOLDER_TOKEN']
            or receipt.get('pr_number') != pr or receipt.get('fingerprint') != fingerprint
            or not receipt.get('document_id')
            or not receipt.get('verification', {}).get('content_verified')):
        raise PublishError('已发布回执与当前报告不一致，保留现场等待核对')
    return {**receipt, 'changed': False,
            'url': cfg['FEISHU_DOMAIN'] + '/docx/' + receipt['document_id']}


def publish(config, pr):
    settings = (config.get('reports') or {}).get('feishu') or {}
    if not settings.get('env_file'):
        raise PublishError('请配置 reports.feishu.env_file')
    cfg = credentials(settings['env_file'])
    root = store_paths(config).data_root / 'feishu-publish'
    receipt = _published_receipt(config, cfg, root, pr)
    if receipt is not None:
        return receipt
    root.mkdir(exist_ok=True)
    conn = sqlite3.connect(root / 'publish-lock.db', timeout=0)
    try:
        try:
            conn.execute('BEGIN IMMEDIATE')
        except sqlite3.OperationalError as error:
            # Only contention at this dedicated mutex is a deferral. Result
            # DB errors, disk errors and uncertain remote writes remain errors.
            code = getattr(error, 'sqlite_errorcode', None)
            # Python 3.10 does not expose sqlite_errorcode on exceptions.
            busy = (code & 0xff in (5, 6) if isinstance(code, int) else
                    str(error).partition(':')[0] in ('database is locked',
                        'database table is locked', 'database schema is locked'))
            if not busy:
                raise
            return {'pr_number': pr, 'status': 'deferred', 'changed': False,
                    'reason': 'publication_lock_busy', 'retry': 'next_scan'}
        # Another publisher may have completed between the first read and lock
        # acquisition. Re-read the current evidence and receipt under the lock.
        receipt = _published_receipt(config, cfg, root, pr)
        if receipt is not None:
            return receipt
        pointer = result_docs.generate(config, pr)
        version = Path(pointer['version'])
        raw = (version / 'feishu-plan.json').read_bytes()
        if result_docs.digest(raw) != pointer['files']['feishu-plan.json']:
            raise PublishError('待发布内容校验失败')
        plan = json.loads(raw)
        worker = Publisher(Feishu(cfg), cfg['FEISHU_TEST_FOLDER_TOKEN'], root,
                           domain=cfg.get('FEISHU_DOMAIN', ''))
        def still_current():
            return result_docs.digest(result_docs.encoded(result_docs.load_report(config, pr)).encode()) == pointer['fingerprint']
        receipt = worker.publish(pointer, plan, still_current=still_current)
        receipt['url'] = cfg['FEISHU_DOMAIN'] + '/docx/' + receipt['document_id']
        conn.commit()
        return receipt
    finally:
        conn.close()


def scan(config):
    with sqlite3.connect(store_paths(config).pr_db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        prs = [r[0] for r in conn.execute('SELECT pr_number FROM pr_results ORDER BY pr_number')]
    results, errors, deferred = [], [], []
    for pr in prs:
        try:
            result = publish(config, pr)
            (deferred if result.get('status') == 'deferred' else results).append(result)
        except (PublishError, OSError, ValueError, KeyError, sqlite3.Error) as error:
            errors.append({'pr_number': pr, 'error': str(error)})
    return {'published': sum(r['changed'] for r in results), 'unchanged': sum(not r['changed'] for r in results),
            'deferred': len(deferred), 'deferred_results': deferred,
            'results': results, 'errors': errors}
