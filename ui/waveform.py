"""A small, local RMS envelope for the History scrubber. Never decode on the UI thread."""
from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, QThread, QThreadPool, QTimer, pyqtSignal

from audio_codec import RATE, open_pcm


def envelope(path, duration_ms: int, columns: int, cancelled: threading.Event):
    """One energy measurement per bar, including actual pauses and leading silence."""
    total = round(duration_ms * RATE / 1000)
    if not 0 < total <= 9 * 3600 * RATE or columns <= 0:
        return ()
    bars = []
    start = 0
    with open_pcm(path) as reader:
        for i in range(columns):
            end = round((i + 1) * total / columns)
            left = end - start
            power = 0.0
            while left > 0:
                if cancelled.is_set():
                    return ()
                raw = reader.readframes(min(left, RATE * 2))
                if not raw:
                    break
                samples = np.frombuffer(raw, '<i2').astype(np.float32)
                power += float(np.dot(samples, samples))
                left -= len(samples)
            bars.append(math.sqrt(power / max(1, end - start)))
            start = end
    # A short peak must not flatten the entire lecture. No synthetic bars.
    ceiling = max(40.0, float(np.percentile(bars, 98)))
    return tuple(min(1.0, v / ceiling) for v in bars)


class _Decode(QRunnable):
    def __init__(self, key, cancelled, ready):
        super().__init__()
        self.key, self.cancelled, self.ready = key, cancelled, ready

    def run(self):
        if self.cancelled.is_set():
            return
        try:
            path, _, _, ms, columns = self.key
            bars = envelope(path, ms, columns, self.cancelled)
            if bars and not self.cancelled.is_set():
                self.ready.emit(self.key, self.cancelled, bars)
        except Exception:
            # The Qt player may still support this file. Keep the ordinary seek rail.
            logging.getLogger(__name__).debug('No audio overview', exc_info=True)


class Waveforms(QObject):
    """Serial and cancellable. Only an open recording gets decoded; no cache files."""
    changed = pyqtSignal(object)
    _ready = pyqtSignal(object, object, object)

    def __init__(self, parent):
        super().__init__(parent)
        self._cache = OrderedDict()
        self._cancelled = threading.Event()
        self._key = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setThreadPriority(QThread.Priority.LowPriority)
        self._defer = QTimer(self)
        self._defer.setSingleShot(True)
        self._defer.timeout.connect(self._start)
        self._ready.connect(self._complete)

    def request(self, path, ms, columns):
        self.stop()
        if not path or ms <= 0:
            return
        try:
            stat = path.stat()
        except OSError:
            return
        self._key = (path, stat.st_mtime_ns, stat.st_size, ms, columns)
        if self._key in self._cache:
            self._cache.move_to_end(self._key)
            self.changed.emit(self._cache[self._key])
        else:
            self._cancelled = threading.Event()
            self._defer.start(240)

    def _start(self):
        if self._key and not self._cancelled.is_set():
            self._pool.start(_Decode(self._key, self._cancelled, self._ready))

    def _complete(self, key, token, bars):
        if token is not self._cancelled or token.is_set():
            return
        self._cache[key] = bars
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        self.changed.emit(bars)

    def stop(self):
        self._defer.stop()
        self._cancelled.set()
        self._pool.clear()
        self._key = None
        self.changed.emit(())
