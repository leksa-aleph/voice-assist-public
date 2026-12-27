"""Local, opt-in copies of the exact PCM streams already sent to speech recognition."""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import threading
import time
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import numpy as np

from audio_codec import FLAC_LEVEL, RATE, open_pcm, pcm_blocks, silence_frames, verified_flac, verified_opus, wave_writer

MAX_FRAMES = 8 * 3600 * RATE
_ACTIVE = set()
_ACTIVE_LOCK = threading.Lock()
_FINALIZE = threading.Lock()       # bound CPU/disk load after consecutive Stop clicks
_TRACK_FILE = re.compile(r'track-[0-9]+\.(?:wav|flac|opus)')
_PLAYBACK_FILE = re.compile(r'(?:playback|track-[0-9]+)\.(?:wav|flac|opus)')
_LOG = logging.getLogger(__name__)


def asset_dir(sid: str) -> Path:
    from history import history_dir
    if not isinstance(sid, str) or re.fullmatch(r'[0-9]{8}-[0-9]{6}(?:-[0-9a-f]{4,12})?', sid) is None:
        raise ValueError('Некорректный сеанс')
    return history_dir() / 'recordings' / sid


def is_recording(sid: str) -> bool:
    with _ACTIVE_LOCK:
        return sid in _ACTIVE


def records() -> Path:
    from history import history_dir
    return history_dir() / 'recordings'


def manifest(sid: str):
    try:
        folder = asset_dir(sid)
        data = json.loads((folder / 'audio.json').read_text(encoding='utf-8'))
        playback = data.get('playback', 'playback.wav')  # v1 legacy sessions
        tracks = data.get('tracks')
        if (not isinstance(playback, str) or not _PLAYBACK_FILE.fullmatch(playback)
                or not isinstance(tracks, list) or not tracks or not (folder / playback).is_file()):
            return None
        for track in tracks:
            name = track.get('file', '')
            if not isinstance(name, str) or not _TRACK_FILE.fullmatch(name) or not (folder / name).is_file():
                return None
        return data
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def playback_path(sid: str):
    data = manifest(sid)
    return asset_dir(sid) / data.get('playback', 'playback.wav') if data else None


def remove(sid: str) -> None:
    if not is_recording(sid):
        directory = asset_dir(sid)
        if directory.is_dir() and not directory.is_symlink():
            shutil.rmtree(directory)


def atomic_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as out:
            json.dump(data, out, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _mix_blocks(folder, tracks, end):
    with ExitStack() as stack:
        readers = [stack.enter_context(open_pcm(folder / t['file'])) for t in tracks]
        for start in range(0, end, RATE):
            count = min(RATE, end - start)
            output = np.zeros(count, dtype=np.int32)
            for track, reader in zip(tracks, readers):
                offset = track['offset']
                lo = max(start, offset)
                hi = min(start + count, offset + track['frames'])
                if hi > lo:
                    payload = reader.readframes(hi - lo)
                    if len(payload) != (hi - lo) * 2:
                        raise ValueError('Дорожка короче сохранённой шкалы времени')
                    output[lo-start:hi-start] += np.frombuffer(payload, dtype='<i2')
            yield np.clip(output, -32768, 32767).astype('<i2').tobytes()


def _write_legacy_playback(folder, tracks, end):
    if len(tracks) == 1 and not tracks[0]['offset']:
        return tracks[0]['file']
    target = folder / 'playback.wav'
    tmp = target.with_suffix('.wav.part')
    try:
        with wave_writer(tmp) as out:
            for block in _mix_blocks(folder, tracks, end):
                out.writeframesraw(block)
        with tmp.open('r+b') as saved:
            os.fsync(saved.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target.name


def _unlink_or_keep(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _LOG.warning('Не удалось убрать временный файл %s: %s', path.name, exc)


def _publish_audio(folder, meta, check, *, codec='flac', level=FLAC_LEVEL):
    tracks = meta['tracks']
    end = max(t['offset'] + t['frames'] for t in tracks)
    recovery = folder / 'audio-recovery.json'
    atomic_json(recovery, {**meta, 'state': 'uncompressed'})
    if codec == 'wav':
        playback = _write_legacy_playback(folder, tracks, end)
        atomic_json(folder / 'audio.json', {**meta, 'version': 2, 'codec': 'wav', 'playback': playback})
        _unlink_or_keep(recovery)
        return ''
    def encode(path, pcm, count):
        if codec == 'opus':
            verified_opus(path, pcm, count, check, bitrate=level)
        else:
            verified_flac(path, pcm, count, check, level=level)

    created = []
    try:
        compact = []
        for track in tracks:
            # For one source, keep a single file for playback even if it starts late.
            # The decoder skips exactly these extra zeros before passing it to ASR.
            leading = track['offset'] if len(tracks) == 1 else 0
            target = folder / Path(track['file']).with_suffix('.' + codec)
            with open_pcm(folder / track['file']) as src:
                encode(target, chain(silence_frames(leading), pcm_blocks(src, check)), leading + track['frames'])
            created.append(target)
            compact.append({**track, 'file': target.name, 'leading_frames': leading})
        if len(compact) == 1:
            playback = compact[0]['file']
        else:
            target = folder / ('playback.' + codec)
            encode(target, _mix_blocks(folder, tracks, end), end)
            created.append(target)
            playback = target.name
        check()
        atomic_json(folder / 'audio.json', {**meta, 'version': 2, 'tracks': compact,
                                            'codec': codec, 'playback': playback})
    except Exception as exc:
        # Until publication, the uncompressed tracks are the authoritative data.
        for path in created:
            _unlink_or_keep(path)
        playback = _write_legacy_playback(folder, tracks, end)
        atomic_json(folder / 'audio.json', {**meta, 'version': 2, 'codec': 'wav', 'playback': playback})
        _unlink_or_keep(recovery)
        _LOG.warning('Сжатие аудио не завершено, сохранён WAV: %s', exc)
        return 'Сжатие не завершено, запись сохранена в WAV'
    # The atomic manifest now points to fully checked compressed audio. Never unlink WAV before it.
    for track in tracks:
        _unlink_or_keep(folder / track['file'])
    _unlink_or_keep(recovery)
    return ''


class AudioRecorder:
    def __init__(self, sid: str, on_done=None, *, codec='flac', level=FLAC_LEVEL):
        self.sid = sid
        self.folder = asset_dir(sid)
        self.base = time.time()
        self.started = time.monotonic()
        self._q = queue.Queue(maxsize=512)
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._cancel_compression = threading.Event()
        self._dropped = 0
        self._on_done = on_done
        self._codec = codec
        self._level = level
        self._worker = threading.Thread(target=self._run, name='recording-save', daemon=False)
        with _ACTIVE_LOCK:
            if sid in _ACTIVE:
                raise ValueError('Запись уже идёт')
            _ACTIVE.add(sid)
        self._worker.start()

    def push(self, key: str, kind: str, name: str | None, samples, clock: float):
        if kind not in ('mic', 'mon', 'bot') or not len(samples):
            return
        frame = round((clock - self.started) * RATE) - len(samples)
        with self._lock:
            if self._stopped.is_set():
                return
            if frame + len(samples) > MAX_FRAMES:
                self._dropped += 1
                return
            try:
                # The engine owns the input buffer and does not mutate it after enqueue.
                self._q.put_nowait((key, kind, name, samples, frame))
            except queue.Full:
                self._dropped += 1

    def close(self):
        with self._lock:
            self._stopped.set()

    def cancel_compression(self):
        """Skip/interrupt compression, but keep the recorded audio as WAV."""
        self._cancel_compression.set()

    def _check_compression(self):
        if self._cancel_compression.is_set():
            raise InterruptedError('Сжатие отменено')

    def wait(self, timeout=None):
        self._worker.join(timeout)
        return not self._worker.is_alive()

    def _timed_blocks(self):
        # Loading a native model can delay Python callbacks. A burst of queued
        # samples then closes the apparent gap. Wait for the clock to advance
        # before deciding how much silence (if any) is actually missing.
        pending = {}
        ends = {}
        tolerance = round(RATE * .15)

        def flush(key):
            first, blocks, count, minimum = pending.pop(key)
            end = ends[key]
            gap = minimum if minimum > tolerance else 0
            cursor = end + gap
            for kind, name, block in blocks:
                yield key, kind, name, block, cursor
                cursor += len(block)
            ends[key] = cursor

        while not self._stopped.is_set() or not self._q.empty():
            try:
                key, kind, name, block, frame = self._q.get(timeout=.08)
            except queue.Empty:
                continue
            if key not in ends:
                ends[key] = max(0, frame)
            gap = frame - ends[key]
            if key in pending or gap > tolerance:
                first, blocks, count, minimum = pending.get(key, (frame, [], 0, gap))
                blocks.append((kind, name, block))
                minimum = min(minimum, gap - count)
                pending[key] = first, blocks, count + len(block), minimum
                if minimum <= tolerance or frame - first >= RATE * .1 or len(blocks) >= 512:
                    yield from flush(key)
            else:
                yield key, kind, name, block, ends[key]
                ends[key] += len(block)
        for key in list(pending):
            yield from flush(key)

    def _run(self):
        tracks = {}
        stream_error = ''
        created = False
        try:
            for key, kind, name, block, frame in self._timed_blocks():
                if key not in tracks:
                    if not created:
                        self.folder.mkdir(parents=True, exist_ok=False)
                        created = True
                    filename = f'track-{len(tracks) + 1}.wav'
                    f = wave_writer(self.folder / filename)
                    tracks[key] = (f, dict(file=filename, kind=kind, name=name, offset=max(0, frame), frames=0))
                f, track = tracks[key]
                end = track['offset'] + track['frames']
                # Small callback jitter isn't a dropout; real gaps are retained as silence.
                if track['frames'] and frame - end > RATE * .15:
                    delta = frame - end
                    for silence in silence_frames(delta):
                        f.writeframesraw(silence)
                    track['frames'] += delta
                if name and not track['name']:
                    track['name'] = name
                data = np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0)
                f.writeframesraw(np.clip(data * 32768, -32768, 32767).astype('<i2').tobytes())
                track['frames'] += len(block)
        except Exception as exc:
            stream_error = str(exc)
        finally:
            for f, _ in tracks.values():
                try:
                    f.close()
                except Exception as exc:
                    stream_error = stream_error or str(exc)
        finalize_notice = ''
        try:
            meta_tracks = [t for _, t in tracks.values() if t['frames']]
            if created and meta_tracks:
                total = max(t['offset'] + t['frames'] for t in meta_tracks)
                meta = dict(base=self.base, duration=total/RATE, tracks=meta_tracks, dropped=self._dropped)
                if stream_error:
                    atomic_json(self.folder / 'audio-recovery.json', {**meta, 'state': 'capture-error'})
                else:
                    with _FINALIZE:
                        finalize_notice = _publish_audio(self.folder, meta, self._check_compression,
                                                         codec=self._codec, level=self._level)
        except Exception as exc:
            stream_error = str(exc)
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE.discard(self.sid)
            if self._on_done:
                notice = ('Часть звука не записалась' if self._dropped else '')
                self._on_done(stream_error or '; '.join(x for x in (notice, finalize_notice) if x))
