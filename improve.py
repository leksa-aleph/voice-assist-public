"""Second pass over completed recordings; never overwrites the live transcript."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import re
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import session_audio as audio
from audio_codec import open_pcm, pcm_blocks, wave_writer

from paths import resource_path

MODEL = resource_path('models/diarization/nemotron.q8.gguf')
EXE = resource_path('runtime/nemo/bin/nemo-speech.exe')
WINDOW = 10 * audio.RATE
JOBS: dict[str, Improvement] = {}


def read(sid: str):
    try:
        return json.loads((audio.asset_dir(sid) / 'improved.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def clean_display(text: str) -> str:
    # Keep single dashes, hyphenated words, and every character in the stored transcript.
    return re.sub(r'(?:[—–⸺⸻─][ \t]*)+[—–⸺⸻─]', '—', text)


@contextmanager
def diarization_input(path, leading_frames, check):
    """Nemotron takes a WAV starting at the track's real first sample."""
    if path.suffix == '.wav' and not leading_frames:
        yield path
        return
    # Keep decoded audio out of the session folder and never keep a duplicate.
    with tempfile.TemporaryDirectory(prefix='voice-assist-diarization-') as tmp:
        wav = Path(tmp) / 'input.wav'
        with open_pcm(path, skip=leading_frames, check=check) as src, wave_writer(wav) as out:
            for block in pcm_blocks(src, check):
                out.writeframesraw(block)
        check()
        yield wav


def cut_at_pause(a: np.ndarray) -> int:
    """Prefer a sustained pause over a quiet consonant near a ten-second boundary."""
    hop = 320  # 20 ms
    power = np.mean(a.reshape(-1, hop) ** 2, axis=1)
    # Relative to this clip's *own* speech level, not a fixed volume gate.
    quiet = power <= np.percentile(power, 85) * .003
    edge, best, cut = len(power), -1., 0
    while edge > 275:  # avoid very short windows on pause-rich material
        if not quiet[edge - 1]:
            edge -= 1
            continue
        first = edge - 1
        while first and quiet[first - 1]:
            first -= 1
        if edge - first >= 12:  # at least 240 ms of quiet
            # A genuine gap between turns is safer than a clause break. Among
            # similar gaps choose the later one to retain more context.
            score = min(30, edge - first) + edge / len(power)
            if score > best:
                best, cut = score, max(275, (first + edge) // 2)
        edge = first
    if cut:
        return hop * cut
    # No pause: the least energetic 20 ms of the last second.
    return hop * (len(power) - 50 + int(np.argmin(power[-50:])))


def iter_chunks(path, vad, check, *, leading_frames=0):
    """At most ten seconds; prefer splitting at a low-energy point."""
    with open_pcm(path, skip=leading_frames, check=check) as reader:
        start, carry = 0, b''
        while True:
            check()
            block = carry + reader.readframes(WINDOW - len(carry) // 2)
            if not block:
                return
            a = np.frombuffer(block, dtype='<i2').astype(np.float32) / 32768
            carry = b''
            if len(a) == WINDOW:
                cut = cut_at_pause(a)
                carry = block[cut * 2:]
                a = a[:cut]
            # Keep the original VAD and timestamps; no decoder-dependent seek is needed.
            # Quiet, intelligible speech is still speech. Only digital silence can
            # be skipped without asking the VAD (e.g. gaps in a Discord track).
            if len(a) >= 512 and np.any(a) and np.max(vad.probs(a)) >= .30:
                yield start/audio.RATE, a
            start += len(a)


OVERLAP = 'Говорят одновременно'


class SpeakerIndex:
    """Only examine segments that can touch a word, even on multi-hour recordings."""

    def __init__(self, spans):
        self.spans = sorted(spans, key=lambda s: s['start'])
        self.starts, self.ends = [], []
        end = 0.
        for s in self.spans:
            self.starts.append(s['start'])
            end = max(s['end'], end)
            self.ends.append(end)

    def between(self, lo, hi):
        first = bisect_right(self.ends, lo)
        last = bisect_left(self.starts, hi)
        return self.spans[first:last]


def speaker_at(lo, hi, spans):
    """One mixed audio stream has one ASR hypothesis, not one per simultaneous voice."""
    if isinstance(spans, SpeakerIndex):
        spans = spans.between(lo, hi)
    hits = [(max(lo, r['start']), min(hi, r['end']), r['speaker']) for r in spans
            if r['start'] < hi and r['end'] > lo]
    threshold = min(.035, (hi-lo)*.35)
    best, speaker = 0., '?'
    for i, (left, right, who) in enumerate(hits):
        if right - left < threshold:
            continue
        for a, b, other in hits[:i]:
            if who != other and min(right, b) - max(left, a) >= threshold:
                return OVERLAP
        length = right - left
        if length > best + 1e-6:
            best, speaker = length, who
        elif abs(length - best) <= 1e-6 and who != speaker:
            speaker = '?'
    return speaker


def phrase_rows(chunks, track, spans, base, labels, translator=None):
    from translate_onnx import translate_for_display
    offset = track['offset']/audio.RATE
    source = track['file']
    kind = track['kind']
    speakers = SpeakerIndex(spans) if kind == 'mon' else None
    result = []
    for chunk_time, words in chunks:
        items = []
        for word in words:
            lo = max(0., chunk_time + word.start)
            hi = max(lo+.025, chunk_time + word.end)
            if kind == 'mon':
                spk = speaker_at(lo, hi, speakers)
                if spk not in ('?', OVERLAP):
                    k = source, spk
                    if k not in labels:
                        labels[k] = f'Говорящий {len(labels) + 1}'
                    spk = labels[k]
            else:
                spk = track['name'] or ('Микрофон' if kind == 'mic' else 'Discord')
            items.append([lo+offset, hi+offset, spk, word.text])
        # An untimed word can bridge two turns by one speaker, never an overlap.
        for i in range(1, len(items)-1):
            if (items[i][2] == '?' and items[i-1][2] == items[i+1][2]
                    and items[i-1][2] != OVERLAP):
                items[i][2] = items[i-1][2]
        current = None
        for lo, hi, who, text in items:
            if current and current['who'] == who and lo - current['end'] < 1.0:
                current['text'] += ' ' + text
                current['end'] = max(current['end'], hi)
            else:
                current = dict(t=base+lo, offset=lo, end=hi, who=who, src=source, text=text)
                result.append(current)
    if translator is not None:
        for row in result:
            tr = translate_for_display(translator, row['text'])
            if tr and tr != row['text']:
                row['tr'] = tr
    return result


class Improvement:
    def __init__(self, sid, prefer_gpu, translate):
        self.sid = sid
        self.prefer_gpu = prefer_gpu
        self.translate = translate
        self.status = 'Подготовка…'
        self.error = ''
        self.finished = False
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, name='improve-recording', daemon=False)

    def start(self):
        self._thread.start()

    def cancel(self):
        self._cancel.set()

    def check(self):
        if self._cancel.is_set():
            raise InterruptedError('Обработка остановлена')

    def diarize(self, path):
        if not EXE.is_file() or not MODEL.is_file():
            raise RuntimeError('Модель разметки Nemotron не найдена')
        out = path.with_suffix('.diar.tmp')
        cmd = [str(EXE), 'diarize', str(path), '--model', str(MODEL), '--device', 'cpu',
               '--preset', 'v3-offline', '--format', 'json', '-o', str(out), '--force']
        try:
            with subprocess.Popen(cmd, cwd=str(EXE.parent), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
                while True:
                    if self._cancel.is_set():
                        proc.terminate()
                        self.check()
                    try:
                        _, err = proc.communicate(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if proc.returncode:
                    raise RuntimeError('Nemotron не смог разметить голоса: ' +
                                       err.decode('utf-8', 'replace').strip().splitlines()[-1][:200]
                                       if err.strip() else 'Nemotron не смог разметить голоса')
            return json.loads(out.read_text(encoding='utf-8-sig'))['segments']
        finally:
            out.unlink(missing_ok=True)

    def _run(self):
        import asr_onnx
        stt = None
        try:
            self.check()
            meta = audio.manifest(self.sid)
            if meta is None:
                raise RuntimeError('Нет завершённой записи')
            folder = audio.asset_dir(self.sid)
            stt = asr_onnx.GigaAM(resource_path('models/onnx'), gpu=self.prefer_gpu, threads=3, v4=True)
            vad = asr_onnx.SileroVad(resource_path('models/onnx') / 'silero_vad_v6.onnx')
            translator = None
            if self.translate:
                from translate_onnx import Translator
                translator = Translator(resource_path('models/translate'))
            result = []
            labels = {}
            n = len(meta['tracks'])
            for i, track in enumerate(meta['tracks'], 1):
                self.check()
                if re.fullmatch(r'track-[0-9]+\.(?:wav|flac|opus)', track['file']) is None:
                    raise ValueError('Некорректная дорожка')
                filename = folder / track['file']
                self.status = f'Расшифровка: {i}/{n}'
                leading = track.get('leading_frames', 0)
                chunks = [(t, stt.recognize([a])[0].words) for t, a in
                          iter_chunks(filename, vad, self.check, leading_frames=leading)]
                if not any(words for _, words in chunks):
                    continue
                spans = []
                if track['kind'] == 'mon':
                    self.status = f'Разметка голосов: {i}/{n}'
                    with diarization_input(filename, leading, self.check) as wav:
                        spans = self.diarize(wav)
                result.extend(phrase_rows(chunks, track, spans, meta['base'], labels, translator))
            self.check()
            if not result:
                raise RuntimeError('Не удалось найти речь в записи')
            result.sort(key=lambda x: x['t'])
            audio.atomic_json(folder / 'improved.json', result)
            self.status = 'Готово'
        except Exception as exc:
            self.error = str(exc)
            self.status = self.error
        finally:
            try:
                if stt is not None and stt.gpu:
                    asr_onnx.release_gpu(stt)
            finally:
                self.finished = True


def start(sid: str, prefer_gpu: bool, translate: bool):
    if any(not j.finished for j in JOBS.values()):
        raise RuntimeError('Другая запись ещё обрабатывается')
    for old, j in list(JOBS.items()):
        if j.finished:
            JOBS.pop(old)
    if audio.is_recording(sid) or audio.manifest(sid) is None:
        raise RuntimeError('Аудио ещё не сохранено')
    job = JOBS[sid] = Improvement(sid, prefer_gpu, translate)
    job.start()
    return job
