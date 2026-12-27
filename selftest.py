"""
Самопроверка без окна: voice-assist.exe --selftest

Ничего не трогает в настройках. Проверяет, что модели грузятся, как быстро
считает процессор, работает ли видеокарта,
переводчик и чтение файлов. Отчёт -
%TEMP%\\voice-assist-selftest.txt (у оконной сборки нет консоли).
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
import wave
from pathlib import Path


def run() -> int:
    out = Path(tempfile.gettempdir()) / 'voice-assist-selftest.txt'
    lines: list[str] = []
    ok = True

    def say(s: str):
        lines.append(s)
        try:
            print(s)
        except Exception:
            pass

    def step(name, fn):
        nonlocal ok
        t0 = time.perf_counter()
        try:
            res = fn()
            say(f'[ok] {name}: {res} ({time.perf_counter() - t0:.1f} с)')
        except Exception as e:
            ok = False
            say(f'[!!] {name}: {e}')
            lines.append(traceback.format_exc())

    import numpy as np
    import onnxruntime as ort
    import asr_onnx

    say(f'onnxruntime {ort.__version__}, {", ".join(ort.get_available_providers())}')
    say(f'процессор: {os.cpu_count()} потоков')
    v4 = asr_onnx.gigaam_v4_enabled()
    say(f'GigaAM v{4 if v4 else 3}')
    md = asr_onnx.model_dir()
    a = np.zeros(4 * asr_onnx.SAMPLE_RATE, dtype=np.float32)
    a[::97] = 0.01

    def speed(m):
        m.recognize([a])
        t0 = time.perf_counter()
        m.recognize([a])
        return f'x{4 / (time.perf_counter() - t0):.0f}'

    def cpu():
        from recognition_process import RecognitionProcess
        model = RecognitionProcess(False)
        try:
            return speed(model)
        finally:
            model.close_worker()

    step('распознавание на процессоре', cpu)

    def gpu():
        from recognition_process import RecognitionProcess
        m = RecognitionProcess(True)
        try:
            if not m.gpu:
                return f'нет ({m.gpu_error})'
            return speed(m)
        finally:
            m.close_worker()

    step('распознавание на видеокарте', gpu)

    def components():
        from PyQt6.QtMultimedia import QMediaPlayer
        from paths import resource_path
        import improve, engine, session_audio
        if sys.platform == 'win32':
            from pycaw.pycaw import AudioUtilities
            from proctap._native import ProcessLoopback
            from proctap.backends.windows import WindowsBackend
        if not improve.EXE.is_file() or not improve.MODEL.is_file():
            raise FileNotFoundError('Не найдены файлы Nemotron')
        return 'Qt Multimedia, аудио, Nemotron'

    step('компоненты', components)

    def translate():
        import translate_onnx
        if not translate_onnx.available():
            return 'не установлен'
        tr = translate_onnx.Translator(translate_onnx.model_dir())
        tr.translate('Hello.')
        t0 = time.perf_counter()
        text = tr.translate('A recursive function is a function that calls itself.')
        return f'{1000 * (time.perf_counter() - t0):.0f} мс: {text}'

    step('перевод', translate)

    def files():
        import file_transcribe
        p = Path(tempfile.gettempdir()) / 'voice-assist-selftest.wav'
        with wave.open(str(p), 'wb') as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            t = np.arange(44100 * 2) / 44100
            x = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
            w.writeframes(np.repeat(x, 2).tobytes())
        dur, chunks = file_transcribe.decode(p)
        n = sum(len(c) for c in chunks)
        p.unlink()
        return f'{n / 16000:.2f} с звука из wav'

    step('чтение файлов', files)
    out.write_text('\n'.join(lines), encoding='utf-8')
    return 0 if ok else 1
