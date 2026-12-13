"""Regenerable local vector store backed by sqlite-vec.

The store keeps only vectors and their identity keys. Chunk text, pages, spans,
boxes and citations stay in the canonical chunk and block files. The database
file is separate from the session database, so deleting it loses nothing that
cannot be rebuilt from chunks.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Lock
import time
from typing import Iterable, Protocol
import uuid

import numpy as np


SCHEMA_VERSION = 1
# sqlite-vec 0.1.9 rejects KNN queries with k above this value.
_MAX_KNN_K = 4096
# vec0 allocates storage per partition in blocks of this many vectors. The default (1024)
# reserves 4 MiB per document at 1024 dimensions and makes small partitions slow to scan.
_VEC0_CHUNK_SIZE = 64


class VectorStoreError(RuntimeError):
    """The vector store could not be opened or used. DenseRetriever reports it as an embedding error,
    so hybrid search falls back to BM25."""


@dataclass(frozen=True)
class VectorIdentity:
    """Everything that decides which vector a text gets."""

    embed_model: str
    model_identity: str | None
    embed_config: tuple[tuple[str, object], ...] = ()

    @property
    def key(self) -> str:
        payload = [self.embed_model, self.model_identity, list(self.embed_config)]
        return "vid:" + hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VectorHit:
    document_id: str
    document_version: str
    chunk_id: str
    text_sha256: str
    score: float


class VectorStore(Protocol):
    def generation(self) -> str: ...

    def known_rows(self, document_id: str, document_version: str, identity: VectorIdentity,
                   dim: int) -> set[tuple[str, str]]: ...

    def upsert(self, document_id: str, document_version: str, identity: VectorIdentity,
               rows: Iterable[tuple[str, str, np.ndarray]]) -> None: ...

    def delete_scope(self, document_id: str, document_version: str) -> int: ...

    def delete_stale(self, active_scopes: Iterable[tuple[str, str]]) -> int: ...

    def search(self, query_vector: np.ndarray, allowed_scopes: Iterable[tuple[str, str]], k: int,
               identity: VectorIdentity, eligible: dict[tuple[str, str], set[tuple[str, str]]] | None = None,
               ) -> list[VectorHit]: ...

    def snapshot_ref(self, allowed_scopes: Iterable[tuple[str, str]], identity: VectorIdentity,
                     dim: int) -> str: ...

    def close(self) -> None: ...


def _scope_key(document_id: str, document_version: str, identity_key: str, dim: int) -> str:
    payload = json.dumps([document_id, document_version, identity_key, dim], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _vector_table(dim: int) -> str:
    if type(dim) is not int or dim < 1:
        raise VectorStoreError("임베딩 차원이 올바르지 않습니다.")
    return f"vec_d{dim}"


def _hit_order(hit: VectorHit):
    return (-hit.score, hit.document_id, hit.document_version, hit.chunk_id)


class SqliteVecStore:
    """sqlite-vec store with one partition per (document, version, identity, dimension).

    Every operation opens its own connection, so threads never share one. Writes use
    BEGIN IMMEDIATE so a scope is replaced in a single transaction.
    """

    def __init__(self, path: Path, *, busy_timeout_ms: int = 30000):
        self.path = Path(path)
        self.busy_timeout_ms = busy_timeout_ms
        self._schema_lock = Lock()

    # -------------------------------------------------------------- connection
    def _connect(self) -> sqlite3.Connection:
        try:
            import sqlite_vec
        except ImportError as error:
            raise VectorStoreError("sqlite-vec 패키지를 불러오지 못했습니다.") from error
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000, isolation_level=None,
                                   check_same_thread=False)
        except (OSError, sqlite3.Error) as error:
            raise VectorStoreError(f"벡터 저장소를 열지 못했습니다 ({type(error).__name__}).") from error
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except (AttributeError, sqlite3.Error) as error:
            conn.close()
            raise VectorStoreError(f"sqlite-vec 확장을 불러오지 못했습니다 ({type(error).__name__}).") from error
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
            self._ensure_wal(conn)
            conn.execute("PRAGMA synchronous = NORMAL")
            # A deleted or older store file is (re)created here; current stores skip the write lock.
            if not self._schema_current(conn):
                self._ensure_schema(conn)
        except sqlite3.Error as error:
            conn.close()
            raise VectorStoreError(f"벡터 저장소를 준비하지 못했습니다 ({type(error).__name__}).") from error
        return conn

    def _ensure_wal(self, conn: sqlite3.Connection) -> None:
        # WAL persists in the file. Switching needs an exclusive lock that the busy timeout does not
        # cover, so only a new file switches, under a lock, with a bounded retry for other processes.
        if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            return
        with self._schema_lock:
            deadline = time.monotonic() + self.busy_timeout_ms / 1000
            while True:
                try:
                    conn.execute("PRAGMA journal_mode = WAL")
                    return
                except sqlite3.OperationalError as error:
                    if "locked" not in str(error) and "busy" not in str(error):
                        raise
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)

    @staticmethod
    def _schema_current(conn: sqlite3.Connection) -> bool:
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"store_meta", "vector_rows"} <= tables:
            return False
        version = conn.execute("SELECT value FROM store_meta WHERE key = 'schema_version'").fetchone()
        generation = conn.execute("SELECT value FROM store_meta WHERE key = 'generation'").fetchone()
        return version is not None and version[0] == str(SCHEMA_VERSION) and generation is not None

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        with self._schema_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                version = conn.execute("SELECT value FROM store_meta WHERE key = 'schema_version'").fetchone()
                if version is not None and version[0] != str(SCHEMA_VERSION):
                    # The store is regenerable: drop anything written in another layout.
                    for (name,) in conn.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'vec_d%' "
                            "AND sql LIKE 'CREATE VIRTUAL TABLE%'").fetchall():
                        conn.execute(f'DROP TABLE IF EXISTS "{name}"')
                    conn.execute("DROP TABLE IF EXISTS vector_rows")
                    conn.execute("DELETE FROM store_meta")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS vector_rows ("
                    " rowid INTEGER PRIMARY KEY,"
                    " scope_key TEXT NOT NULL, document_id TEXT NOT NULL, document_version TEXT NOT NULL,"
                    " chunk_id TEXT NOT NULL, text_sha256 TEXT NOT NULL,"
                    " embed_model TEXT NOT NULL, model_identity TEXT, embed_config TEXT NOT NULL,"
                    " identity_key TEXT NOT NULL, dim INTEGER NOT NULL,"
                    " UNIQUE (scope_key, chunk_id, text_sha256))")
                conn.execute("CREATE INDEX IF NOT EXISTS vector_rows_scope "
                             "ON vector_rows (document_id, document_version)")
                conn.execute("INSERT OR IGNORE INTO store_meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
                conn.execute("INSERT OR IGNORE INTO store_meta VALUES ('generation', ?)", (uuid.uuid4().hex,))
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def _run(self, operation, *, write: bool = False):
        conn = self._connect()
        try:
            if not write:
                return operation(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = operation(conn)
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
            return result
        except sqlite3.Error as error:
            raise VectorStoreError(f"벡터 저장소 작업에 실패했습니다 ({type(error).__name__}).") from error
        finally:
            conn.close()

    @staticmethod
    def _bump_generation(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE store_meta SET value = ? WHERE key = 'generation'", (uuid.uuid4().hex,))

    @staticmethod
    def _ensure_vector_table(conn: sqlite3.Connection, dim: int) -> str:
        table = _vector_table(dim)
        conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0("
                     f"scope_key TEXT PARTITION KEY, embedding float[{dim}] distance_metric=cosine, "
                     f"chunk_size={_VEC0_CHUNK_SIZE})")
        return table

    @staticmethod
    def _delete_rows(conn: sqlite3.Connection, where: str, params: tuple) -> int:
        rows = conn.execute(f"SELECT rowid, dim FROM vector_rows WHERE {where}", params).fetchall()
        by_dim = {}
        for rowid, dim in rows:
            by_dim.setdefault(dim, []).append(rowid)
        existing = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for dim, rowids in by_dim.items():
            table = _vector_table(dim)
            if table in existing:
                conn.executemany(f"DELETE FROM {table} WHERE rowid = ?", [(rowid,) for rowid in rowids])
        conn.executemany("DELETE FROM vector_rows WHERE rowid = ?", [(rowid,) for rowid, _ in rows])
        return len(rows)

    # -------------------------------------------------------------- protocol
    def generation(self) -> str:
        return self._run(lambda conn: conn.execute(
            "SELECT value FROM store_meta WHERE key = 'generation'").fetchone()[0])

    def known_rows(self, document_id, document_version, identity, dim):
        scope = _scope_key(document_id, document_version, identity.key, dim)
        return self._run(lambda conn: {
            (chunk_id, text_sha256) for chunk_id, text_sha256 in conn.execute(
                "SELECT chunk_id, text_sha256 FROM vector_rows WHERE scope_key = ?", (scope,))
        })

    def upsert(self, document_id, document_version, identity, rows):
        rows = list(rows)
        if not rows:
            return

        def write(conn):
            dims = {int(np.asarray(vector).size) for _, _, vector in rows}
            if len(dims) != 1:
                raise VectorStoreError("한 범위의 임베딩 차원이 서로 다릅니다.")
            dim = dims.pop()
            table = self._ensure_vector_table(conn, dim)
            scope = _scope_key(document_id, document_version, identity.key, dim)
            # Rows for this document version under another model, digest, config or dimension are stale.
            removed = self._delete_rows(conn, "document_id = ? AND document_version = ? AND scope_key != ?",
                                        (document_id, document_version, scope))
            if removed:
                self._bump_generation(conn)
            config = json.dumps(list(identity.embed_config), ensure_ascii=False)
            for chunk_id, text_sha256, vector in rows:
                vector = np.asarray(vector, dtype=np.float32).reshape(-1)
                if not np.isfinite(vector).all():
                    raise VectorStoreError("임베딩 벡터에 유한하지 않은 값이 있습니다.")
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO vector_rows (scope_key, document_id, document_version, chunk_id,"
                    " text_sha256, embed_model, model_identity, embed_config, identity_key, dim)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (scope, document_id, document_version, chunk_id, text_sha256, identity.embed_model,
                     identity.model_identity, config, identity.key, dim))
                if cursor.rowcount:
                    conn.execute(f"INSERT INTO {table} (rowid, scope_key, embedding) VALUES (?, ?, ?)",
                                 (cursor.lastrowid, scope, vector.tobytes()))

        self._run(write, write=True)

    def delete_scope(self, document_id, document_version):
        def write(conn):
            removed = self._delete_rows(conn, "document_id = ? AND document_version = ?",
                                        (document_id, document_version))
            if removed:
                self._bump_generation(conn)
            return removed

        return self._run(write, write=True)

    def delete_stale(self, active_scopes):
        active = {(str(document_id), str(version)) for document_id, version in active_scopes}

        def write(conn):
            stored = conn.execute("SELECT DISTINCT document_id, document_version FROM vector_rows").fetchall()
            removed = 0
            for document_id, version in stored:
                if (document_id, version) not in active:
                    removed += self._delete_rows(conn, "document_id = ? AND document_version = ?",
                                                 (document_id, version))
            if removed:
                self._bump_generation(conn)
            return removed

        return self._run(write, write=True)

    def search(self, query_vector, allowed_scopes, k, identity, eligible=None):
        if type(k) is not int or k < 1:
            raise ValueError("k는 1 이상의 정수여야 합니다.")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        dim = int(query.size)
        table = _vector_table(dim)
        scopes = sorted({(str(document_id), str(version)) for document_id, version in allowed_scopes})

        def read(conn):
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                                (table,)).fetchone():
                return []
            hits = []
            for document_id, version in scopes:
                scope = _scope_key(document_id, version, identity.key, dim)
                stored_count = conn.execute("SELECT COUNT(*) FROM vector_rows WHERE scope_key = ?",
                                            (scope,)).fetchone()[0]
                if not stored_count:
                    continue
                allowed_rows = eligible.get((document_id, version), set()) if eligible is not None else None
                scored, rows = None, None
                if allowed_rows is None or stored_count == len(allowed_rows):
                    # Fast path: the stored rows are expected to be exactly the eligible rows.
                    scored = self._knn(conn, table, scope, query, min(stored_count, k), stored_count)
                    rows = self._row_keys(conn, [rowid for rowid, _ in scored])
                    if allowed_rows is not None and any(rows.get(rowid) not in allowed_rows for rowid, _ in scored):
                        scored = None  # The sets differ; account for every excluded row below.
                if scored is None:
                    rows = {rowid: (chunk_id, text_sha256) for rowid, chunk_id, text_sha256 in conn.execute(
                        "SELECT rowid, chunk_id, text_sha256 FROM vector_rows WHERE scope_key = ?", (scope,))}
                    wanted = sum(1 for row in rows.values() if row in allowed_rows)
                    if not wanted:
                        continue
                    # Asking for every excluded row as well keeps exactly k eligible rows in the KNN result.
                    scored = self._knn(conn, table, scope, query, min(stored_count, k + (stored_count - wanted)),
                                       stored_count)
                for rowid, score in scored:
                    row = rows.get(rowid)
                    if row is None or (allowed_rows is not None and row not in allowed_rows):
                        continue
                    hits.append(VectorHit(document_id, version, row[0], row[1], score))
            hits.sort(key=_hit_order)
            return hits[:k]

        return self._run(read)

    @staticmethod
    def _row_keys(conn, rowids):
        rows = {}
        for start in range(0, len(rowids), 500):
            batch = rowids[start:start + 500]
            rows.update({rowid: (chunk_id, text_sha256) for rowid, chunk_id, text_sha256 in conn.execute(
                f"SELECT rowid, chunk_id, text_sha256 FROM vector_rows WHERE rowid IN ({','.join('?' * len(batch))})",
                batch)})
        return rows

    @staticmethod
    def _knn(conn, table, scope, query, needed, stored_count):
        """Return (rowid, cosine) for the `needed` nearest rows plus every row tied with the last one.

        sqlite-vec breaks distance ties by storage order, so rows tied at the cutoff are all kept
        and the caller orders them by chunk_id.
        """
        size = min(stored_count, needed + 1)
        while size <= _MAX_KNN_K:
            scored = [(rowid, 1.0 - float(distance)) for rowid, distance in conn.execute(
                f"SELECT rowid, distance FROM {table} WHERE embedding MATCH ? AND k = ? AND scope_key = ?",
                (query.tobytes(), size, scope))]
            if len(scored) <= needed or size >= stored_count or scored[needed - 1][1] != scored[-1][1]:
                return scored
            size = min(stored_count, size * 2)
        # Above the sqlite-vec KNN limit, score the partition exactly in NumPy.
        stored = conn.execute(f"SELECT rowid, embedding FROM {table} WHERE scope_key = ?", (scope,)).fetchall()
        matrix = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in stored])
        norms = np.linalg.norm(matrix, axis=1) * float(np.linalg.norm(query))
        cosines = (matrix @ query) / np.where(norms == 0, 1.0, norms)
        return [(rowid, float(score)) for (rowid, _), score in zip(stored, cosines)]

    def snapshot_ref(self, allowed_scopes, identity, dim):
        scopes = sorted({(str(document_id), str(version)) for document_id, version in allowed_scopes})

        def read(conn):
            digest = hashlib.sha256(f"{identity.key}:{dim}".encode("utf-8"))
            for document_id, version in scopes:
                scope = _scope_key(document_id, version, identity.key, dim)
                for chunk_id, text_sha256 in conn.execute(
                        "SELECT chunk_id, text_sha256 FROM vector_rows WHERE scope_key = ? "
                        "ORDER BY chunk_id, text_sha256", (scope,)):
                    digest.update(json.dumps([document_id, version, chunk_id, text_sha256],
                                             ensure_ascii=False).encode("utf-8"))
            return f"sqlite-vec:sha256:{digest.hexdigest()}"

        return self._run(read)

    def close(self) -> None:
        # Connections are per operation; nothing stays open.
        return None
