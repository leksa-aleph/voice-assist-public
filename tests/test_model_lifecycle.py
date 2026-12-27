"""When native model construction overlaps the audio-only click, no stale publish."""
from pathlib import Path
from threading import Event, Thread
import time
from unittest.mock import patch
import tempfile
import unittest

import asr_onnx
import config
import engine


class ModelLifecycle(unittest.TestCase):
    def test_audio_only_invalidates_an_incomplete_load_and_accepts_a_new_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.exercise(Path(tmp))

    def exercise(self, directory):
        transcriber = engine.TranscriberEngine()
        transcriber._capture_loop = lambda *_: None
        is_building, may_complete = Event(), Event()
        releases, builds = [], []
        entered = []

        class STT:
            gpu = False
            gpu_error = ''
            want_gpu = False

        def build():
            stt = STT()
            builds.append(stt)
            if len(builds) == 1:
                is_building.set()
                assert may_complete.wait(5)
            return stt

        def warm(stt, _embedder):
            entered.append(stt)

        with patch.object(config, 'config_dir', lambda: directory), \
             patch.object(asr_onnx, 'SileroVad', lambda *_: object()), \
             patch.object(asr_onnx, 'SpeakerEmbedder', lambda *_: object()), \
             patch.object(asr_onnx, 'release_gpu', releases.append), \
             patch.object(transcriber, '_make_stt', build), \
             patch.object(transcriber, '_warmup', warm), \
             patch.object(transcriber, '_tune_threads', lambda *_: None):
            ticket = transcriber.begin_model_load()
            loader = Thread(target=transcriber.load_models, args=(ticket,))
            loader.start()
            try:
                self.assertTrue(is_building.wait(3))
                self.assertIs(transcriber.state, engine.EngineState.LOADING)
                self.assertTrue(transcriber.start(None, 'fixture', audio_only=True))
                self.assertTrue(ticket.is_set())
                transcriber._on_capture_ready(transcriber._stop_event)
                self.assertIs(transcriber.state, engine.EngineState.RUNNING)
                self.assertTrue(transcriber.audio_only_active)
                self.assertIsNone(transcriber.stt)
                self.assertIsNone(transcriber.vad)
            finally:
                may_complete.set()
                loader.join(6)
            self.assertFalse(loader.is_alive())
            self.assertIs(transcriber.state, engine.EngineState.RUNNING)
            self.assertFalse(entered, 'the canceled result got as far as warmup')
            self.assertEqual(releases, builds)
            transcriber.stop()
            self.assertIs(transcriber.state, engine.EngineState.IDLE)
            limit = time.monotonic() + 3
            while not transcriber.can_exit():
                self.assertLess(time.monotonic(), limit)
                time.sleep(.01)
            transcriber.load_models()
            self.assertIs(transcriber.state, engine.EngineState.READY)
            self.assertIs(transcriber.stt, builds[1])
            self.assertEqual(entered, [builds[1]])


if __name__ == '__main__':
    unittest.main()
