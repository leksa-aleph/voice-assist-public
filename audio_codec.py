"""Exact 16 kHz mono PCM transport for session WAV/FLAC files."""
from __future__ import annotations

import hashlib
import os
import wave
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np

RATE = 16000
SAMPLE_WIDTH = 2
from audio_defaults import FLAC_LEVEL
CHUNK = RATE
ZERO = bytes(CHUNK * SAMPLE_WIDTH)


def _noop():
    pass


class _FrameReader:
    def __init__(self, frames):
        self._frames = iter(frames)
        self._tail = bytearray()

    def readframes(self, count):
        size = count * SAMPLE_WIDTH
        while len(self._tail) < size:
            frame = next(self._frames, None)
            if frame is None:
                break
            if (frame.sample_rate != RATE or len(frame.layout.channels) != 1
                    or frame.format.name not in ('s16', 's16p')):
                raise ValueError('Запись не является моно PCM16 / 16 кГц')
            self._tail.extend(frame.to_ndarray().astype('<i2', copy=False).tobytes())
        data = bytes(self._tail[:size])
        del self._tail[:size]
        return data


def _opus_frames(container):
    import av
    # FFmpeg already applies Opus preskip/end padding. Resample its 48 kHz
    # decoder output, including the final resampler flush, back to 16 kHz.
    resampler = av.AudioResampler(format='s16', layout='mono', rate=RATE)
    for frame in container.decode(audio=0):
        if frame.sample_rate != 48000 or len(frame.layout.channels) != 1:
            raise ValueError('Неверный формат Opus')
        yield from resampler.resample(frame)
    yield from resampler.resample(None)


@contextmanager
def open_pcm(path, *, skip=0, check=_noop):
    """Yield a WAV-like PCM reader; skip only storage padding, not timeline gaps."""
    path = Path(path)
    if not isinstance(skip, int) or skip < 0:
        raise ValueError('Некорректное начало дорожки')
    if path.suffix.lower() == '.wav':
        with wave.open(str(path), 'rb') as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, RATE):
                raise ValueError('Неверный формат дорожки')
            if skip:
                reader.setpos(skip)
            yield reader
        return
    suffix = path.suffix.lower()
    if suffix not in ('.flac', '.part', '.opus'):
        raise ValueError('Неизвестный формат аудио')
    import av
    compressed_opus = suffix == '.opus'
    with av.open(str(path), 'r', format='ogg' if compressed_opus else 'flac') as container:
        reader = _FrameReader(_opus_frames(container) if compressed_opus else container.decode(audio=0))
        left = skip
        while left:
            check()
            count = min(CHUNK, left)
            if len(reader.readframes(count)) != count * SAMPLE_WIDTH:
                raise ValueError('Дорожка короче её начала')
            left -= count
        yield reader


def pcm_blocks(reader, check=_noop):
    while True:
        check()
        block = reader.readframes(CHUNK)
        if not block:
            return
        yield block


def silence_frames(count):
    while count:
        n = min(count, CHUNK)
        yield ZERO[:n * SAMPLE_WIDTH]
        count -= n


def wave_writer(path):
    f = wave.open(str(path), 'wb')
    f.setparams((1, SAMPLE_WIDTH, RATE, 0, 'NONE', 'not compressed'))
    return f


def verified_flac(path: Path, blocks, expected_frames: int, check=_noop, *, level=FLAC_LEVEL):
    """Write a temporary FLAC and publish only after a full PCM round trip."""
    import av
    tmp = path.with_suffix(path.suffix + '.part')
    expected = hashlib.sha256()
    frames = 0
    try:
        with av.open(str(tmp), 'w', format='flac') as out:
            stream = out.add_stream('flac', rate=RATE)
            stream.codec_context.layout = 'mono'
            stream.codec_context.format = 's16'
            stream.codec_context.options = {'compression_level': str(level), 'threads': '1'}
            for block in blocks:
                check()
                if not block or len(block) % SAMPLE_WIDTH:
                    raise ValueError('Повреждён блок PCM')
                expected.update(block)
                data = np.frombuffer(block, dtype='<i2').astype(np.int16, copy=False)
                frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format='s16', layout='mono')
                frame.sample_rate = RATE
                frames += frame.samples
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        if not frames or frames != expected_frames:
            raise ValueError('Число кадров FLAC не совпадает с записанной дорожкой')
        received = hashlib.sha256()
        decoded_frames = 0
        with open_pcm(tmp) as reader:
            for block in pcm_blocks(reader, check):
                received.update(block)
                decoded_frames += len(block) // SAMPLE_WIDTH
        if received.digest() != expected.digest() or decoded_frames != frames:
            raise ValueError('PCM после проверки FLAC отличается от оригинала')
        with tmp.open('r+b') as saved:
            os.fsync(saved.fileno())
        check()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)



def verified_opus(path: Path, blocks, expected_frames: int, check=_noop, *, bitrate=24_000):
    """Lossy voice storage. Validate decoding, channel count and exact duration."""
    import av
    temp = path.with_suffix('.part.opus')
    frames = 0
    try:
        with av.open(str(temp), 'w', format='ogg') as out:
            stream = out.add_stream('libopus', rate=RATE)
            stream.codec_context.layout = 'mono'
            stream.codec_context.format = 's16'
            stream.codec_context.options = {'application': 'voip', 'vbr': 'constrained', 'threads': '1'}
            stream.bit_rate = bitrate
            for block in blocks:
                check()
                if not block or len(block) % SAMPLE_WIDTH:
                    raise ValueError('Некорректный блок PCM')
                data = np.frombuffer(block, dtype='<i2').astype(np.int16, copy=False)
                frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format='s16', layout='mono')
                frame.sample_rate = RATE
                frame.time_base = Fraction(1, RATE)
                frame.pts = frames
                frames += frame.samples
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        if not frames or frames != expected_frames:
            raise ValueError('Число исходных кадров Opus не совпадает')
        with open_pcm(temp) as reader:
            total = sum(len(block) // SAMPLE_WIDTH for block in pcm_blocks(reader, check))
        if total != frames:
            raise ValueError('Длительность декодированного Opus не совпадает')
        if temp.stat().st_size >= frames * SAMPLE_WIDTH + 44:
            raise ValueError('Opus не уменьшил файл')
        with temp.open('r+b') as saved:
            os.fsync(saved.fileno())
        check()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
