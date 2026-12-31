"""공구 문서를 MongoDB에서 읽고 쓴다. MongoDB를 직접 아는 파일은 이것뿐이다(docs/tool_db.md). ROS 없이 동작한다.

  gadgetool.tools          공구 하나에 문서 하나. _id는 공구 이름
  gadgetool.tool_changes   바꾸기 전과 뒤. 되돌리기와, 도중에 끊긴 변경을 찾는 데 쓴다

읽은 것은 기억해 두고 refresh를 부를 때만 다시 읽는다. 로봇이 움직이는 동안 MongoDB를 기다리지 않게 하려는 것이다.
읽을 때마다 같은 내용을 사본(~/gadgetool_data/tools/<이름>.json)으로 남긴다. MongoDB에 닿지 않으면 그 사본을 쓴다.

주소는 GT_MONGO_URI. 비우면 NEO4J_HTTP_URL과 같은 PC의 27017번이고, 그것도 없으면 이 PC다. off면 MongoDB를 보지 않고 사본 파일만 읽는다."""
import hashlib
import json
import os
import threading
import time
from typing import NamedTuple
from urllib.parse import urlsplit
import uuid

DB, TOOLS, CHANGES = 'gadgetool', 'tools', 'tool_changes'
WAIT_MS = 2000                # MongoDB를 찾을 때 기다리는 시간
RETRY = 30.0                  # 닿지 않았으면 이 시간(초) 동안은 다시 찾지 않고 사본을 쓴다
SCHEMA = 1                    # 문서의 모양이 바뀌면 올린다


class RepoError(Exception):
    """사용자에게 그대로 보여 줄 까닭"""


class Snapshot(NamedTuple):
    items: dict               # {공구 이름: 문서}. _id는 뺀다. 지운 공구는 {'id', 'removed': True, ...}
    source: str               # mongo: 방금 읽음, copy: 닿지 않아 사본을 씀, file: GT_MONGO_URI=off
    version: str              # 내용으로 만든 값. 내용이 같으면 어디서 읽었든 같다


_reading, _clients, _kept = threading.RLock(), {}, {}         # _kept: {(주소, 사본 폴더): (Snapshot, 읽은 시각, 실패한 시각)}


def _log():
    try:
        from rclpy.logging import get_logger
        return get_logger('tool_repo')
    except ImportError:
        import logging
        return logging.getLogger('tool_repo')


def address():
    uri = os.getenv('GT_MONGO_URI')
    if uri:
        return uri
    return f"mongodb://{urlsplit(os.getenv('NEO4J_HTTP_URL') or '').hostname or 'localhost'}:27017"


def shown_address():
    """화면에 보일 주소. 비밀번호가 들어 있어도 드러나지 않게 한다."""
    uri = address()
    return uri.split('://', 1)[0] + '://' + uri.rsplit('@', 1)[1] if '@' in uri else uri


def short(error):
    """pymongo의 오류에는 서버 목록까지 길게 붙는다. 까닭만 남긴다."""
    return str(error).split(', Timeout:')[0][:150]


def database():
    """gadgetool 데이터베이스. 여기서는 접속하지 않고 처음 쓸 때 접속한다."""
    uri = address()
    if uri == 'off':
        raise RepoError('GT_MONGO_URI=off라서 MongoDB를 쓰지 않습니다.')
    key = os.getpid(), uri                                    # 프로세스를 나누면 접속을 함께 쓸 수 없다
    if key not in _clients:
        try:
            from pymongo import MongoClient
        except ImportError as error:
            raise RepoError('pymongo가 없습니다. sudo apt install python3-pymongo') from error
        try:
            _clients[key] = MongoClient(uri, serverSelectionTimeoutMS=WAIT_MS, connectTimeoutMS=WAIT_MS, socketTimeoutMS=2 * WAIT_MS,
                                        journal=True)         # 디스크에 적힌 뒤에 답을 받는다. 전원이 나가도 변경 기록이 Neo4j보다 늦지 않다
        except Exception as error:
            raise RepoError(f'MongoDB 주소가 잘못되었습니다: {error}') from error
    return _clients[key][DB]


# 사본 ----------------------------------------------------------------------
def data_dir():
    """기록과 공구 값 사본을 두는 폴더"""
    return os.path.expanduser(os.getenv('GT_DATA_DIR', '~/gadgetool_data'))


def folder_path():
    return os.path.join(data_dir(), 'tools')


def files(folder=None):
    """{이름: 문서}. 읽지 못한 파일과, 한국어 이름이 없는 옛 tool_known 파일은 뺀다."""
    folder, out = folder or folder_path(), {}
    if not os.path.isdir(folder):
        return out
    for name in sorted(os.listdir(folder)):
        if not name.endswith('.json'):
            continue
        try:
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                item = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(item, dict) and (item.get('removed') is True or item.get('ko')):
            out[str(item.get('id') or name[:-5])] = item
    return out


def _copy(items):
    """내용이 달라진 사본만 다시 쓴다. 쓰다가 꺼져도 앞의 사본이 남는다."""
    folder = folder_path()
    try:
        old = files(folder)
        if not items and old:                                 # 새로 띄운 빈 MongoDB나 틀린 주소일 수 있다. 하나 남은 사본을 지우지 않는다
            _log().warning(f'MongoDB({shown_address()})에 공구가 하나도 없습니다. 사본은 지우지 않았습니다: {folder}')
            return
        os.makedirs(folder, exist_ok=True)
        for name, item in items.items():
            if old.get(name) == item:
                continue
            path = os.path.join(folder, f'{name}.json')
            part = f'{path}.{os.getpid()}-{threading.get_ident()}.new'
            with open(part, 'w', encoding='utf-8') as f:
                json.dump(item, f, ensure_ascii=False, indent=2)
                f.write('\n')
            os.replace(part, path)
        for name in set(old) - set(items):                    # 되돌리기로 없어진 문서. 남겨 두면 MongoDB가 꺼졌을 때 되살아난다
            os.remove(os.path.join(folder, f'{name}.json'))
    except OSError as error:
        _log().warning(f'공구 사본을 쓰지 못했습니다. MongoDB가 꺼지면 옛 값을 쓰게 됩니다: {error}')


# 읽기 ----------------------------------------------------------------------
def _snapshot(items, source):
    items = dict(sorted(items.items()))
    text = json.dumps(items, ensure_ascii=False, sort_keys=True, default=str)
    return Snapshot(items, source, hashlib.sha1(text.encode()).hexdigest())


def plain(doc):
    return {'id': str(doc['_id']), **{k: v for k, v in doc.items() if k != '_id'}}


def snapshot():
    """기억해 둔 공구 문서들. 처음에만 MongoDB에서 읽는다."""
    if address() == 'off':
        return _snapshot(files(), 'file')
    kept = _kept.get((address(), folder_path()))
    return kept[0] if kept else refresh()


def refresh(force=False):
    """다시 읽는다. 닿지 않으면 마지막으로 읽은 것이나 사본을 쓰고, RETRY초 동안은 다시 기다리지 않는다(force면 바로 다시 찾는다)."""
    if address() == 'off':
        return snapshot()
    key = address(), folder_path()
    with _reading:
        kept, _, failed = _kept.get(key, (None, 0.0, None))
        if kept and failed is not None and not force and time.monotonic() - failed < RETRY:
            return kept
        try:
            items = {str(d['_id']): plain(d) for d in database()[TOOLS].find()}
        except Exception as error:                            # pymongo가 없거나 서버에 닿지 않음
            if failed is None:
                _log().warning(f'MongoDB({shown_address()})에서 공구를 읽지 못해 사본을 씁니다: {short(error)}')
            now = _snapshot(kept.items if kept else files(), 'copy')
            _kept[key] = now, time.monotonic(), time.monotonic()
            return now
        if failed is not None:
            _log().info('MongoDB에 다시 닿았습니다.')
        now = _snapshot(items, 'mongo')
        if not kept or kept.version != now.version or failed is not None:
            _copy(items)
        _kept[key] = now, time.monotonic(), None
        return now


# 쓰기 ----------------------------------------------------------------------
class ToolRepo:
    """db는 pymongo 데이터베이스처럼 이름으로 컬렉션을 주는 것. 비면 database()를 쓴다. 닿지 않으면 RepoError"""

    def __init__(self, db=None, clock=time.time):
        self.db, self.clock = db, clock

    def _do(self, name, work):
        try:
            return work((self.db if self.db is not None else database())[name])
        except RepoError:
            raise
        except Exception as error:
            raise RepoError(f'MongoDB에 닿지 않습니다: {short(error)}') from error

    def doc(self, tool):
        """지움 표시까지 그대로. 없으면 None"""
        got = self._do(TOOLS, lambda c: c.find_one({'_id': tool}))
        return plain(got) if got else None

    def docs(self):
        return {str(d['_id']): plain(d) for d in self._do(TOOLS, lambda c: list(c.find()))}

    def put(self, tool, doc):
        """문서 하나를 통째로 바꾼다. None이면 없앤다."""
        if doc is None:
            self._do(TOOLS, lambda c: c.delete_one({'_id': tool}))
        else:
            self._do(TOOLS, lambda c: c.replace_one({'_id': tool}, {**doc, '_id': tool, 'id': tool}, upsert=True))

    def begin(self, tool, action, before, after, graph=None):
        """바꾸기 전에 적는다. 한 공구를 두 곳에서 함께 바꾸지 못하게 막는다. 돌려준 번호로 finish하지 않은 것은 도중에 끊긴 변경이다."""
        change = {'_id': f'{self.clock():.3f}-{uuid.uuid4().hex[:8]}', 'tool': tool, 'action': action, 'state': 'started',
                  'at': self.clock(), 'before': before, 'after': after, 'graph': graph}
        def write(changes):
            changes.create_index('tool', name='one_at_a_time', unique=True, partialFilterExpression={'state': 'started'})
            changes.insert_one(change)
        try:
            self._do(CHANGES, write)
        except RepoError as error:
            if type(error.__cause__).__name__ != 'DuplicateKeyError':
                raise
            raise RepoError(f'{tool}에 끝나지 않은 변경이 있습니다. 잠시 뒤에 다시 하고, 계속 이러면 gt-tool doctor --fix를 실행하세요.') from error
        return change['_id']

    def finish(self, change, state):
        """state는 done, cancelled(없던 일로 함), undone(나중에 되돌림)"""
        self._do(CHANGES, lambda c: c.update_one({'_id': change}, {'$set': {'state': state}}))

    def changes(self, tool=None, state=None):
        """새 것부터"""
        want = {k: v for k, v in (('tool', tool), ('state', state)) if v}
        return sorted(self._do(CHANGES, lambda c: list(c.find(want))), key=lambda d: (d['at'], d['_id']), reverse=True)


def set_hang(tool, values, repo=None, action='맞춘 자리'):
    """걸기 치수의 일부만 바꾼다. 문서가 없으면 False"""
    repo = repo or ToolRepo()
    before = repo.doc(tool)
    if not before or before.get('removed') or not isinstance(before.get('hang'), dict):
        return False
    after = {**before, 'hang': {**before['hang'], **values}, 'updated_at': repo.clock()}
    change = repo.begin(tool, action, before, after)
    try:
        repo.put(tool, after)
    except RepoError:
        repo.put(tool, before)                                # 답만 끊겼을 수도 있다. 이것도 실패하면 doctor가 되돌린다
        repo.finish(change, 'cancelled')
        raise
    repo.finish(change, 'done')
    return True
