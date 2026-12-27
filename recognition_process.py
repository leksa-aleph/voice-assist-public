"""Keep native ONNX session construction out of the Windows capture process."""
from __future__ import annotations

import multiprocessing
import threading

import asr_onnx


def _recognizer(pipe, gpu):
    # Only the parent owns the audio devices, profile and user interface.
    with pipe:
        try:
            model = asr_onnx.GigaAM(asr_onnx.model_dir(), gpu=gpu, v4=True)
            result = None
            while True:
                pipe.send((True, result, model.gpu, model.gpu_error, asr_onnx.gpu_lost))
                op, arg = pipe.recv()
                if op == 'close':
                    return
                if op == 'recognize':
                    result = model.recognize(arg)
                elif op == 'threads':
                    result = model.set_threads(arg)
                else:
                    raise ValueError('Unknown recognizer command')
        except (EOFError, BrokenPipeError):
            return
        except Exception as error:
            try:
                pipe.send((False, asr_onnx.err_text(error)[:500], False, '', ''))
            except OSError:
                pass


class RecognitionProcess(asr_onnx.GigaAM):
    """One private pipe per model. Serialize live and file batches on that pipe."""
    def __init__(self, gpu):
        self._v4 = True
        self._io = threading.Lock()
        self._closed = False
        ctx = multiprocessing.get_context('spawn')
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(target=_recognizer, args=(child, gpu),
                                    name='Voice Assist ASR', daemon=True)
        try:
            self._process.start()
        finally:
            child.close()
        try:
            self._receive()
        except Exception:
            self.close_worker()
            raise

    def _receive(self):
        if not self._pipe.poll(120):
            raise TimeoutError('Распознавание не ответило за 120 секунд')
        try:
            ok, value, self.gpu, self.gpu_error, lost = self._pipe.recv()
        except EOFError as error:
            raise RuntimeError('Процесс распознавания закрылся') from error
        if not ok:
            raise RuntimeError(value)
        if lost:
            asr_onnx.gpu_lost = lost
        return value

    def _request(self, op, arg):
        with self._io:
            if self._closed:
                raise asr_onnx.GpuReleased()
            self._pipe.send((op, arg))
            return self._receive()

    def recognize(self, audios):
        return self._request('recognize', audios)

    def set_threads(self, threads):
        if threads != 1 or getattr(self, 'threads', 1) != 1:
            self._request('threads', threads)
        self.threads = threads

    def close_worker(self):
        with self._io:
            if self._closed:
                return
            self._closed = True
            try:
                self._pipe.send(('close', None))
            except OSError:
                pass
            self._pipe.close()
            self._process.join(3)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(3)
            if not self._process.is_alive():
                self._process.close()
            self.gpu = False
