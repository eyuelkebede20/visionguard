"""
Single-Thread Queued Database Writer
====================================
Serializes SQLite/PostgreSQL writes from multiple camera pipelines onto one
dedicated worker thread so concurrent camera crossings never hit 'database is locked'.
"""

import logging
import queue
import threading

from database.db_manager import DatabaseManager

log = logging.getLogger("visionguard.db_writer")


class DbWriter:
    """Single background thread draining queued DB write operations sequentially."""

    def __init__(self, db_path=None, database_url=None, max_queue_size=2048):
        self.db_path = db_path
        self.database_url = database_url
        self._queue = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._thread = None
        self._db = None
        self.writes_ok = 0
        self.writes_failed = 0
        self.dropped = 0
        self.dropped_critical = 0

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="DbWriterThread", daemon=True)
        self._thread.start()

    def _get_db(self):
        if self._db is None:
            self._db = DatabaseManager(db_path=self.db_path, database_url=self.database_url)
        return self._db

    def _run(self):
        db = self._get_db()
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            fn_or_method, args, kwargs, done_evt, result_box = item
            try:
                if isinstance(fn_or_method, str):
                    target = getattr(db, fn_or_method)
                    res = target(*args, **kwargs)
                else:
                    res = fn_or_method(db, *args, **kwargs)
                self.writes_ok += 1
                if result_box is not None:
                    result_box["value"] = res
            except Exception as exc:
                self.writes_failed += 1
                log.exception("DbWriter operation failed (%s): %s", fn_or_method, exc)
                if result_box is not None:
                    result_box["error"] = exc
            finally:
                if done_evt is not None:
                    done_evt.set()
                self._queue.task_done()

    def enqueue(self, fn_or_method, *args, **kwargs):
        """Queue a write asynchronously (non-blocking unless queue is full)."""
        self.start()
        try:
            self._queue.put_nowait((fn_or_method, args, kwargs, None, None))
            return True
        except queue.Full:
            self.dropped += 1
            log.warning("DbWriter queue full; dropping write '%s'", fn_or_method)
            return False

    def enqueue_critical(self, fn_or_method, *args, timeout=1.0, **kwargs):
        """Queue a write that must not be silently lost (events/alerts/summary).

        Applies short backpressure instead of dropping. On sustained pressure the write
        is still abandoned, but the loss is counted and logged at error level.
        """
        self.start()
        try:
            self._queue.put((fn_or_method, args, kwargs, None, None), timeout=timeout)
            return True
        except queue.Full:
            self.dropped_critical += 1
            log.error("DbWriter queue full; dropped critical write '%s'", fn_or_method)
            return False

    def stats(self):
        """Return queue depth and write/drop counters for health reporting."""
        return {
            "queue_depth": self._queue.qsize(),
            "queue_max": self._queue.maxsize,
            "writes_ok": self.writes_ok,
            "writes_failed": self.writes_failed,
            "dropped": self.dropped,
            "dropped_critical": self.dropped_critical,
            "running": self._thread is not None and self._thread.is_alive(),
        }

    def enqueue_wait(self, fn_or_method, *args, timeout=5.0, **kwargs):
        """Queue a write and wait for completion (useful for resets and tests)."""
        self.start()
        done_evt = threading.Event()
        result_box = {}
        self._queue.put((fn_or_method, args, kwargs, done_evt, result_box))
        if not done_evt.wait(timeout=timeout):
            raise TimeoutError(f"DbWriter timed out waiting for '{fn_or_method}'")
        if "error" in result_box:
            raise result_box["error"]
        return result_box.get("value")

    def pending_count(self):
        return self._queue.qsize()

    def flush(self, timeout=5.0):
        """Wait until all currently queued operations finish."""
        if self._thread is None or not self._thread.is_alive():
            return True
        done_evt = threading.Event()
        self._queue.put((lambda _db: None, (), {}, done_evt, {}))
        return done_evt.wait(timeout=timeout)

    def stop(self, timeout=5.0):
        if self._thread is None:
            return
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)
        self._thread = None
