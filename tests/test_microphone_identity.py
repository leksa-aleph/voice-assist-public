from threading import Event
import unittest
from unittest.mock import patch


class MicrophoneIdentityTests(unittest.TestCase):
    def test_reused_device_index_never_opens_the_other_microphone(self):
        import audio_source
        import engine
        other = audio_source.AudioInput('5', 'Other device', '')
        wanted = audio_source.AudioInput('7', 'Chosen device', '')
        duplicate = audio_source.AudioInput('8', 'Chosen device', '')
        self.assertIs(audio_source.resolve_microphone('5', 'Chosen device', [other, wanted]), wanted)
        self.assertIsNone(audio_source.resolve_microphone('5', 'Chosen device', [other, wanted, duplicate]))

        transcriber = engine.TranscriberEngine()
        transcriber._mic_selection = ('5', 'Chosen device')
        stop = Event()
        opened = []

        class Stream:
            def start(self): pass
            def stop(self): pass
            def close(self): pass

        class Wake:
            calls = 0
            def clear(self): pass
            def wait(wake, _seconds):
                wake.calls += 1
                if wake.calls == 1:
                    self.assertEqual(opened, [])
                    transcriber.change_microphone('7', name='Chosen device')
                else:
                    stop.set()

        def open_mic(mic, *_):
            opened.append(mic)
            return Stream()

        with patch.object(audio_source, 'list_microphones', return_value=[other, wanted]), \
             patch.object(audio_source, 'open_microphone', side_effect=open_mic):
            transcriber._watchdog_loop(stop, Wake())
        self.assertEqual(opened, ['7'])


if __name__ == '__main__':
    unittest.main()
