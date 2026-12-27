import os, sys, tempfile, threading, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config, history
from ui.history_page import HistoryPage
from ui.audio_controls import AudioFormatBox

class Fake:
    def __init__(self,path,engine):
        self.path=Path(path)
        self.sid,self.base=history.new_file_session(self.path.name)
        self.done=False
        self.error=''
        self.started=self.cancelled=False
        history.jobs[self.sid]=self
    def start(self):
        self.started=True
    def cancel(self):
        self.cancelled=True
    def finish(self):
        history.jobs.pop(self.sid,None)
        self.done=True

def main():
    with tempfile.TemporaryDirectory(prefix='VoiceAssistA6Drop-') as t, patch.object(config,'config_dir',lambda:Path(t)), patch('file_transcribe.FileJob',Fake):
        app=QApplication([])
        eng=NS(stt=None,vad=None,state=NS(name='IDLE'),history=NS(live_id=None,session_id=None),_audio_recorder=None)
        win=NS(engine=eng,config=config.AppConfig(history_enabled=True,history_audio=True),audio_only_active=False,
               load_models=lambda:None,toast=lambda *_:None,save=lambda:None)
        h=HistoryPage(win)
        h.resize(400,500)
        h.show()
        h._tick.stop()

        def wait_for(predicate, timeout=1000):
            until = time.monotonic() + timeout / 1000
            while not predicate() and time.monotonic() < until:
                QTest.qWait(10)
            assert predicate()

        wait_for(lambda: not h._refresh_running)
        reading, release = threading.Event(), threading.Event()
        calls = []

        def slow_history():
            calls.append(threading.get_ident())
            reading.set()
            assert release.wait(2)
            return [history.Session('a6-fixture', Path(t) / 'ignored.jsonl',
                                    title='Проверка списка')]

        with patch.object(history, 'list_sessions', slow_history):
            try:
                begin = time.monotonic()
                h.refresh()
                assert time.monotonic() - begin < .15
                assert reading.wait(.5)
                for _ in range(10):
                    h.refresh()
                assert len(calls) == 1 and calls[0] != threading.get_ident()
            finally:
                release.set()
            wait_for(lambda: not h._refresh_running)
            assert len(calls) == 2
            assert 'a6-fixture' in h.list._rows

        f=Path(t)/'speech.wav'
        f.touch()
        assert h.add_files([str(f)]) and h.view.isVisible()
        sid=h.view.sid
        assert h.view.cancel_file.isVisible() and 'Подготавливаю' in h.view.work_state.text()
        job=history.jobs[sid]
        eng.stt=eng.vad=object()
        h._live_tick()
        assert job.started and 'Распознаю' in h.view.work_state.text()
        history.append(sid,[{'t':job.base+0.25,'who':'?','text':'Синтетическая реплика'}])
        h._live_tick()
        assert 'Синтетическая реплика' in h.view.text.toPlainText()
        QTest.mouseClick(h.view.cancel_file, Qt.MouseButton.LeftButton)
        assert job.cancelled
        job.finish()
        h._live_tick()
        assert not h.view.live and not h.view.cancel_file.isVisible()
        assert 'остановлена' in h.view.work_state.text() and history.load(sid)
        win.audio_only_active=True
        assert not h.add_files([str(f)]) and not history.jobs
        win.audio_only_active=False
        eng.stt=eng.vad=None
        assert h.add_files([str(f)]) and h.view.cancel_file.isVisible()
        failed=h.view.sid
        eng.state.name='ERROR'
        h._live_tick()
        assert failed not in history.jobs and 'Не удалось' in h.view.work_state.text()
        eng.state.name='IDLE'
        assert h.add_files([str(f)])
        queued=h.view.sid
        QTest.mouseClick(h.view.cancel_file, Qt.MouseButton.LeftButton)
        assert queued not in history.jobs and 'остановлена' in h.view.work_state.text()

        h.hide()
        w=QWidget()
        w.move(150,150)
        w.resize(500,400)
        b=AudioFormatBox('flac',w)
        b.move(310,50)
        w.show()
        QCursor.setPos(b.mapToGlobal(b.rect().center()))
        b.showPopup()
        panel=b._menu
        assert panel.isVisible()
        trigger=b.mapToGlobal(QPoint(45,b.height()-1))
        gap=trigger+QPoint(0,4)
        inside=panel.mapToGlobal(panel._panel().center().toPoint())
        outside=panel.mapToGlobal(panel._panel().bottomRight().toPoint())+QPoint(10,10)
        for point in [trigger,gap,inside]:
            assert panel._pointer_contains(point),point
            QCursor.setPos(point)
            panel._watch_pointer()
            assert not panel._closing
        assert not panel._pointer_contains(outside)
        QCursor.setPos(outside)
        panel._watch_pointer()
        assert panel._closing
        QTest.qWait(430)
        assert b._menu is None
        b.showPopup()
        panel=b._menu
        QTest.keyClick(panel, Qt.Key.Key_Escape)
        assert panel._closing
        QTest.qWait(430)
        assert b._menu is None
        w.hide()
        print('PASS: nonblocking coalesced history, file focus, placeholders, progressive text, cancellation, model failure, audio-only guard, menu corridor/animation/Escape')


if __name__ == "__main__":
    main()
