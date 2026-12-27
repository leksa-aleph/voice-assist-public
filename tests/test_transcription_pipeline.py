"""Synthetic speech boundaries, cancellation and session ownership. No hardware or app profile."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import config
import engine
import history
import improve
from asr_onnx import Word
from audio_codec import RATE, wave_writer


class _Vad:
    @staticmethod
    def new_state():
        return []

    @staticmethod
    def __call__(blocks, states):
        return [float(np.any(x)) for x in blocks]


class _Recognizer:
    gpu = False

    def __init__(self):
        self.waiting = threading.Event()
        self.release = threading.Event()

    def recognize(self, audios):
        self.waiting.set()
        assert self.release.wait(5), 'Blocked request not released by the test'
        return [SimpleNamespace(words=[Word('Hello.' if x.sum() > 0 else 'Bye.', .04, .14)])
                for x in audios]


class StopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.overlay = []
        for thing, attr, fn in [
                (config, 'config_dir', lambda: self.root),
                (engine, '_load_discord_app', lambda: None),
                (engine.overlay, 'push_speaking', lambda *args: None),
                (engine.overlay, 'push_clear', lambda: None),
                (engine.overlay, 'push_text', lambda *args: self.overlay.append(args))]:
            mock = patch.object(thing, attr, fn)
            mock.start()
            self.addCleanup(mock.stop)
        self.e = engine.TranscriberEngine()
        self.e._capture_loop = lambda *a: None
        self.e.vad = _Vad()
        self.stt = self.e.stt = _Recognizer()
        self.e._set_state(engine.EngineState.READY)
        self.sessions = []
        self.addCleanup(self.clean)

    def clean(self):
        self.stt.release.set()
        self.e.stop()
        for sid in self.sessions:
            self.wait(sid)
        if self.e._tr is not None:
            self.e._tr.close()

    def start(self):
        self.e.start(None, 'test')
        self.e._on_capture_ready(self.e._stop_event)
        sid = self.e.history.session_id
        self.sessions.append(sid)
        return sid

    def add(self, sign, blocks):
        for _ in range(blocks):
            self.e._enqueue('mon', 'mon', None, np.full(512, sign * .1, np.float32), 'test',
                            stop_event=self.e._stop_event)

    def wait(self, sid):
        deadline = time.monotonic() + 5
        while history.is_finishing(sid):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        return history.load(sid)

    def test_stop_before_model_ready_flushes_the_queued_speech(self):
        self.e.stt = None
        self.e._set_state(engine.EngineState.IDLE)
        self.e.begin_model_load()
        sid = self.start()
        self.assertTrue(self.e.buffering)
        self.add(1, 25)
        self.assertIsNone(self.e._sched)
        token = self.e._stop_event
        self.e.stop()
        self.assertTrue(token.is_set())
        self.assertTrue(self.e.finishing_start)
        self.assertTrue(history.is_finishing(sid))
        self.add(-1, 25)
        self.e._load_ticket = None
        self.e.stt = self.stt
        self.stt.release.set()
        self.e._on_bundle_ready(token, True)
        self.assertEqual([r['text'] for r in self.wait(sid)], ['Hello.'])
        self.assertEqual(self.e.state, engine.EngineState.READY)

    def test_missing_source_retry_and_stale_notification(self):
        self.e.start(None, 'test')
        token = self.e._stop_event
        self.e._on_connections(token, frozenset())
        self.assertEqual(self.e.state, engine.EngineState.STARTING)
        self.e._on_connections(token, frozenset(['mon']))
        self.assertEqual(self.e.state, engine.EngineState.RUNNING)
        self.e._on_connections(token, frozenset())
        self.assertEqual(self.e.state, engine.EngineState.STARTING)
        self.e.stop()
        self.e._on_connections(token, frozenset(['mon']))
        self.assertEqual(self.e.state, engine.EngineState.READY)

    def test_stop_and_immediate_restart_while_first_window_is_in_flight(self):
        first = self.start()
        self.add(1, 25)
        self.assertTrue(self.stt.waiting.wait(2))
        self.e.stop()
        self.assertTrue(history.is_finishing(first))
        with self.assertRaises(RuntimeError):
            history.delete(first)
        second = self.start()
        self.add(-1, 27)
        self.e.stop()
        self.stt.release.set()
        self.assertEqual([r['text'] for r in self.wait(first)], ['Hello.'])
        self.assertEqual([r['text'] for r in self.wait(second)], ['Bye.'])
        self.assertFalse(self.overlay, 'an old result reached the overlay after stop')

    def test_completed_and_unclosed_utterances_saved_once_in_order(self):
        sid = self.start()
        self.add(1, 28)
        self.add(0, 25)
        self.add(-1, 25)
        self.e.stop()
        self.stt.release.set()
        self.assertEqual([r['text'] for r in self.wait(sid)], ['Hello.', 'Bye.'])

    def test_short_final_word_translated_even_when_models_unloaded(self):
        tr = SimpleNamespace(translate_scored=lambda text, keep: ('Привет.', [], 0))
        self.e._start_translator(tr)
        sid = self.start()
        self.add(1, 9)
        self.e.unload_models()
        self.stt.release.set()
        saved = self.wait(sid)
        self.assertEqual([(r['text'], r.get('tr')) for r in saved], [('Hello.', 'Привет.')])

    def test_disabled_history_is_not_recreated_by_a_late_result(self):
        self.e.history.enabled = False
        sid = self.start()
        sched = self.e._sched
        self.add(1, 30)
        self.assertTrue(self.stt.waiting.wait(2))
        self.e.stop()
        self.stt.release.set()
        sched._thread.join(2)
        self.assertFalse(sched._thread.is_alive())
        self.assertFalse((self.root / 'history' / (sid + '.jsonl')).exists())


class OfflineTest(unittest.TestCase):
    def test_quiet_speech_reaches_vad_but_digital_silence_does_not(self):
        with tempfile.TemporaryDirectory() as root:
            for peak, speech, count in [(410, .91, 1), (410, .01, 0), (0, .91, 0)]:
                path = Path(root) / 'test.wav'
                with wave_writer(path) as fd:
                    fd.writeframes(np.tile(np.array([peak, -peak], '<i2'), RATE).tobytes())
                calls = []
                def probs(a):
                    calls.append(a)
                    return np.asarray([speech])
                parts = list(improve.iter_chunks(path, SimpleNamespace(probs=probs), lambda: None))
                self.assertEqual(len(parts), count)
                self.assertEqual(bool(calls), bool(peak))

    def test_choose_gap_between_turns_over_a_quiet_consonant(self):
        a = np.full(10 * RATE, .15, dtype=np.float32)
        a[6*RATE:7*RATE] = 0
        a[9*RATE:9*RATE + 320] = 0
        self.assertEqual(improve.cut_at_pause(a), int(6.5*RATE))

    def test_overlap_requires_two_distinct_simultaneous_speakers(self):
        spans = [dict(start=2., end=4., speaker=2), dict(start=0., end=5., speaker=1),
                 dict(start=4.1, end=4.5, speaker=1)]
        index = improve.SpeakerIndex(spans)
        self.assertEqual(improve.speaker_at(.6, .7, index), 1)
        self.assertEqual(improve.speaker_at(2.2, 2.3, index), improve.OVERLAP)
        self.assertEqual(improve.speaker_at(4.25, 4.45, index), 1)
        self.assertEqual(improve.speaker_at(5.1, 5.3, index), '?')
        turn = [dict(start=0., end=1., speaker=3), dict(start=1., end=2., speaker=4)]
        self.assertEqual(improve.speaker_at(.88, 1.02, turn), 3)
        self.assertEqual(improve.speaker_at(.9, 1.1, turn), '?')
        words = [Word('Сначала', .2, .4), Word('вместе', 2.2, 2.4), Word('затем', 4.2, 4.3)]
        track = dict(file='test', kind='mon', offset=0)
        labels = {}
        rows = improve.phrase_rows([(0., words)], track, spans, 1., labels)
        self.assertEqual([r['who'] for r in rows], ['Говорящий 1', improve.OVERLAP, 'Говорящий 1'])
        self.assertEqual(len(labels), 1)


if __name__ == '__main__':
    unittest.main()
