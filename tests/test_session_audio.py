import tempfile
from unittest.mock import patch
import uuid
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

import config
import history
import improve
import session_audio as audio
from audio_codec import open_pcm, pcm_blocks, wave_writer


class SavedAudioTests(unittest.TestCase):
    def test_buffered_callbacks_do_not_insert_a_false_pause(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'config_dir', lambda: Path(tmp)):
            sid = '20261203-111111-12345678'
            rec = audio.AudioRecorder(sid)
            block = np.full(512, .25, dtype=np.float32)
            for n in range(100):
                elapsed = (n + 1) * len(block) / audio.RATE
                if n >= 3:
                    elapsed = max(2.0, elapsed)
                rec.push('app', 'mon', 'test', block, rec.started + elapsed)
            rec.close()
            self.assertTrue(rec.wait(10))
            self.assertEqual(audio.manifest(sid)['tracks'][0]['frames'], 51200)

    def test_split_sources_and_dropout_keep_timeline(self):
        prior = config.config_dir
        with tempfile.TemporaryDirectory() as d:
            config.config_dir = lambda: Path(d)
            try:
                sid = '20261203-111111-' + uuid.uuid4().hex[:8]
                r = audio.AudioRecorder(sid)
                r.push('app:discord','mon','Discord',np.full(audio.RATE,.125,np.float32),r.started + 1)
                r.push('selected mic','mic','Я',np.full(audio.RATE,-.0625,np.float32),r.started + 2)
                r.push('dc:7','bot','Катя',np.full(audio.RATE,.0625,np.float32),r.started + 3)
                r.push('app:discord','mon','Discord',np.full(audio.RATE,.125,np.float32),r.started + 4)
                r.close()
                r.push('other','mon','not accepted',np.ones(audio.RATE,np.float32),r.started + 5)
                assert r.wait(10)
                saved=audio.manifest(sid)
                self.assertEqual(len(saved['tracks']),3)
                self.assertEqual([x['offset'] for x in saved['tracks']],[0,audio.RATE,2*audio.RATE])
                self.assertEqual(saved['duration'],4.)
                self.assertEqual([x['name'] for x in saved['tracks']],['Discord','Я','Катя'])
                self.assertEqual(saved['codec'], 'flac')
                self.assertTrue(all(x['file'].endswith('.flac') for x in saved['tracks']))
                with open_pcm(audio.playback_path(sid)) as f:
                    vals=np.frombuffer(b''.join(pcm_blocks(f)),dtype='<i2').reshape(4,-1)
                self.assertEqual([int(a[1000]) for a in vals],[4096,-2048,2048,4096])
                self.assertEqual(len(history.list_sessions()),1) # audio-only session remains visible
                history.delete(sid)
                self.assertFalse(audio.asset_dir(sid).exists())
            finally:
                config.config_dir=prior

    def test_labels_keep_known_discord_and_only_assign_unknown_tracks(self):
        w=SimpleNamespace(text='Здесь.',start=.2,end=.4)
        result=improve.phrase_rows([(0,[w])],dict(file='track-1.wav',kind='bot',name='Катя',offset=16000),
                                   [dict(start=.1,end=.6,speaker=1)],10.,{})
        self.assertEqual(result[0]['who'],'Катя')
        self.assertAlmostEqual(result[0]['offset'],1.2)
        unknown=improve.phrase_rows([(0,[w])],dict(file='track-2.wav',kind='mon',name=None,offset=0),
                                    [dict(start=.1,end=.6,speaker=1)],10.,{})
        self.assertEqual(unknown[0]['who'],'Говорящий 1')
        self.assertEqual(improve.clean_display('да ——— нет, по-русски'),'да — нет, по-русски')
        self.assertEqual(improve.clean_display('да — нет, по-русски'),'да — нет, по-русски')


class LosslessAudioTests(unittest.TestCase):
    def setUp(self):
        self.profile = tempfile.TemporaryDirectory()
        self.addCleanup(self.profile.cleanup)
        self.patcher = patch.object(config, 'config_dir', lambda: Path(self.profile.name))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.sid = '20261209-121212-' + uuid.uuid4().hex[:8]
        self.folder = audio.asset_dir(self.sid)
        self.notices = []

    def record(self, data, *, leading=0, cancel=False):
        rec = audio.AudioRecorder(self.sid, self.notices.append)
        block = data.astype(np.float32) / 32768
        rec.push('proc:synthetic.exe', 'mon', 'test source', block,
                 rec.started + (len(block) + leading) / audio.RATE)
        if cancel:
            rec.cancel_compression()
        rec.close()
        self.assertTrue(rec.wait(8))
        return audio.manifest(self.sid)

    def test_pcm_roundtrip_and_single_late_source_has_one_file(self):
        data = np.random.default_rng(63).integers(-32768, 32768, 25_123, dtype=np.int16)
        data[:2] = [-32768, 32767]  # test the edges, not only speech-like samples
        lead = 1_337
        saved = self.record(data, leading=lead)
        track = saved['tracks'][0]
        self.assertEqual((track['offset'], track['leading_frames'], track['frames']),
                         (lead, lead, len(data)))
        self.assertEqual(saved['duration'], (lead + len(data)) / audio.RATE)
        self.assertEqual(sorted(p.suffix for p in self.folder.iterdir()), ['.flac', '.json'])
        with open_pcm(audio.playback_path(self.sid)) as stream:
            self.assertEqual(stream.readframes(lead), bytes(lead * 2))
            self.assertEqual(b''.join(pcm_blocks(stream)), data.astype('<i2').tobytes())
        with open_pcm(audio.playback_path(self.sid), skip=lead) as stream:
            self.assertEqual(b''.join(pcm_blocks(stream)), data.astype('<i2').tobytes())
        self.assertEqual(self.notices, [''])

    def test_legacy_format_migration_and_lossless_recordings(self):
        self.assertEqual(config.AppConfig.from_dict({}).history_audio_format, 'flac')
        self.assertEqual(config.AppConfig.from_dict({'history_audio_format': []}).history_audio_format, 'flac')
        self.assertEqual(config.AUDIO_FORMATS['flac'], ('flac', 8))
        for old, expected in [('flac-fast', 'flac'), ('flac-small', 'flac'), ('flac', 'flac'),
                              ('wav', 'wav'), ('opus-voice', 'opus-voice')]:
            config.save_config(config.AppConfig(history_audio_format=old, use_gpu=True))
            restored = config.load_config()
            self.assertEqual(restored.history_audio_format, expected)
            self.assertTrue(restored.use_gpu)
        for fmt in ('flac', 'wav'):
            with self.subTest(fmt=fmt):
                config.save_config(config.AppConfig(history_audio_format=fmt))
                self.assertEqual(config.load_config().history_audio_format, fmt)
                codec, level = config.AUDIO_FORMATS[fmt]
                sid = '20261209-121212-' + uuid.uuid4().hex[:8]
                rec = audio.AudioRecorder(sid, codec=codec, level=level)
                raw = np.random.default_rng(0).integers(-15000, 15000, 16973, dtype=np.int16)
                rec.push('mic', 'mic', 'test', raw.astype(np.float32) / 32768,
                         rec.started + len(raw) / audio.RATE)
                rec.close()
                self.assertTrue(rec.wait(8))
                self.assertEqual(audio.manifest(sid)['codec'], codec)
                with open_pcm(audio.playback_path(sid)) as reader:
                    self.assertEqual(b''.join(pcm_blocks(reader)), raw.astype('<i2').tobytes())

    def test_opus_voice_multiple_tracks_keep_metadata_and_exact_duration(self):
        rec = audio.AudioRecorder(self.sid, self.notices.append, codec='opus', level=24000)
        a = (0.21*np.sin(np.arange(36257)*2*np.pi*430/audio.RATE)).astype(np.float32)
        b = (.17*np.sin(np.arange(22195)*2*np.pi*602/audio.RATE)).astype(np.float32)
        rec.push('app', 'mon', 'test app', a, rec.started+(len(a)+1337)/audio.RATE)
        rec.push('mic', 'mic', 'test mic', b, rec.started+(len(b)+9135)/audio.RATE)
        rec.close()
        self.assertTrue(rec.wait(10))
        saved = audio.manifest(self.sid)
        self.assertEqual(saved['codec'], 'opus')
        self.assertEqual(saved['playback'], 'playback.opus')
        self.assertEqual([(t['kind'],t['name'],t['offset'],t['frames'],t['file']) for t in saved['tracks']],
                         [('mon','test app',1337,len(a),'track-1.opus'),
                          ('mic','test mic',9135,len(b),'track-2.opus')])
        self.assertFalse(list(self.folder.glob('*.wav')))
        with open_pcm(audio.playback_path(self.sid)) as f:
            self.assertEqual(sum(len(x) for x in pcm_blocks(f)), (len(a)+1337)*2)
        for t, raw, freq in zip(saved['tracks'], (a,b), (430,602)):
            p = self.folder/t['file']
            self.assertLess(p.stat().st_size, len(raw)*2/4)
            with open_pcm(p) as f:
                pcm = np.frombuffer(b''.join(pcm_blocks(f)),dtype='<i2')
                self.assertEqual(len(pcm),len(raw))
                peak = np.argmax(np.abs(np.fft.rfft(pcm[2000:18000])))
                self.assertAlmostEqual(float(peak),freq,delta=1)
        self.assertEqual(self.notices, [''])

    def test_old_wav_and_playback_default_still_load(self):
        self.folder.mkdir(parents=True)
        with wave_writer(self.folder / 'track-1.wav') as f:
            f.writeframes(b'\x13\x7e' * 32)
        with wave_writer(self.folder / 'playback.wav') as f:
            f.writeframes(b'\x13\x7e' * 32)
        audio.atomic_json(self.folder / 'audio.json',
                          dict(tracks=[dict(file='track-1.wav', frames=32, offset=0)]))
        self.assertEqual(audio.playback_path(self.sid).name, 'playback.wav')
        with open_pcm(audio.playback_path(self.sid)) as source:
            self.assertEqual(source.readframes(32), b'\x13\x7e' * 32)

    def test_cancel_publishes_uncompressed_original(self):
        data = np.full(16_000, 2000, np.int16)
        saved = self.record(data, leading=900, cancel=True)
        self.assertEqual((saved['codec'], saved['tracks'][0]['file']), ('wav', 'track-1.wav'))
        self.assertFalse(list(self.folder.glob('*.part')))
        self.assertEqual(self.notices, ['Сжатие не завершено, запись сохранена в WAV'])
        with open_pcm(audio.playback_path(self.sid)) as source:
            self.assertEqual(source.readframes(900), bytes(1800))
            self.assertEqual(b''.join(pcm_blocks(source)), data.astype('<i2').tobytes())

    def test_encoder_failure_preserves_wav_and_no_unverified_flac(self):
        data = np.full(16_000, -2000, np.int16)
        with patch.object(audio, 'verified_flac', side_effect=OSError('fake encoder error')):
            saved = self.record(data)
        self.assertEqual(saved['codec'], 'wav')
        self.assertEqual(audio.playback_path(self.sid).name, 'track-1.wav')
        self.assertFalse(list(self.folder.glob('*.flac')))
        with open_pcm(self.folder / saved['tracks'][0]['file']) as source:
            self.assertEqual(b''.join(pcm_blocks(source)), data.astype('<i2').tobytes())

    def test_even_publication_failure_preserves_raw_and_recovery_metadata(self):
        data = np.full(16_000, 999, np.int16)
        atomic = audio.atomic_json
        def fail_commit(path, content):
            if path.name == 'audio.json':
                raise OSError('fake manifest rename failure')
            atomic(path, content)
        with patch.object(audio, 'atomic_json', side_effect=fail_commit):
            saved = self.record(data)
        self.assertIsNone(saved)
        self.assertTrue((self.folder / 'audio-recovery.json').is_file())
        self.assertFalse(list(self.folder.glob('*.flac')))
        self.assertIn('fake manifest rename failure', self.notices[0])
        with open_pcm(self.folder / 'track-1.wav') as source:
            self.assertEqual(b''.join(pcm_blocks(source)), data.astype('<i2').tobytes())

    def test_chunk_boundaries_and_diarization_pcm_match_legacy_wav(self):
        # Cross two ten-second windows, with deterministic low-energy cut points.
        data = np.full(22 * audio.RATE + 713, 5000, np.int16)
        data[9*audio.RATE+320:9*audio.RATE+640] = 1000
        data[18*audio.RATE+320:18*audio.RATE+640] = -400
        lead = audio.RATE // 3
        saved = self.record(data, leading=lead)
        track = saved['tracks'][0]
        compact = self.folder / track['file']
        legacy = self.folder / 'compare.wav'
        with wave_writer(legacy) as out:
            out.writeframes(data.astype('<i2').tobytes())
        vad = SimpleNamespace(probs=lambda _: np.array([1]))
        def chunks(path, leading=0):
            return [(t, frame.tobytes()) for t, frame in improve.iter_chunks(
                path, vad, lambda:None, leading_frames=leading)]
        wav = chunks(legacy)
        self.assertEqual(len(wav), 3)
        self.assertEqual(chunks(compact, lead), wav)
        with improve.diarization_input(compact, lead, lambda:None) as wav_path:
            self.assertNotEqual(wav_path.parent, self.folder)
            with open_pcm(wav_path) as source:
                self.assertEqual(b''.join(pcm_blocks(source)), data.astype('<i2').tobytes())
        self.assertFalse(wav_path.exists())


if __name__=='__main__':
    unittest.main()
