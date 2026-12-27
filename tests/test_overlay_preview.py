import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from config import AppConfig
from engine import EngineState
import overlay
from ui.pages import OverlayPage


class OverlayPreviewTests(unittest.TestCase):
    def test_draft_is_live_while_geometry_is_transactional(self):
        app = QApplication.instance() or QApplication([])
        saves = []
        win = SimpleNamespace(
            config=AppConfig(), engine=SimpleNamespace(state=EngineState.IDLE),
            save=lambda: None, save_overlay_geometry=lambda *g: saves.append(g),
        )
        ov = overlay.OverlayWindow()
        ov.apply_geometry(20, 20, 360, 160)
        page = OverlayPage(win, ov)
        page.show()
        app.processEvents()
        old = QRect(ov.geometry())
        page._edit_on_screen()
        app.processEvents()
        editor = page._editor
        moved = QRect(old)
        moved.moveLeft(old.left() + 50)
        x = page.preview._zone_widget().left()
        editor.setGeometry(moved)
        app.processEvents()
        self.assertGreater(page.preview._zone_widget().left(), x)
        self.assertEqual(page.preview._target().geometry(), moved)
        self.assertEqual(ov.geometry(), old)
        # Drag the actual centre grip in the miniature while a draft is open.
        mini = page.preview
        centre = mini._zone_widget().center().toPoint()
        before = QRect(editor.geometry())
        QTest.mousePress(mini, Qt.MouseButton.LeftButton, pos=centre)
        self.assertEqual(mini._kind, 'move')
        QTest.mouseMove(mini, centre + QPoint(5, 4))
        QTest.mouseRelease(mini, Qt.MouseButton.LeftButton, pos=centre + QPoint(5, 4))
        self.assertGreater(editor.x(), before.x())
        self.assertGreater(editor.y(), before.y())
        self.assertEqual(editor.size(), before.size())
        self.assertEqual(ov.geometry(), old)
        self.assertFalse(saves)
        page._size(48)
        page._align('right')
        self.assertEqual((editor.style_.font_size, editor.style_.align), (48, 'right'))
        QTest.keyClick(editor, Qt.Key.Key_Escape)
        self.assertEqual(ov.geometry(), old)
        self.assertFalse(saves)
        self.assertIsNone(page.preview.editor)
        page._edit_on_screen()
        page._editor.setGeometry(moved)
        QTest.keyClick(page._editor, Qt.Key.Key_Return)
        self.assertEqual(ov.geometry(), moved)
        self.assertEqual(saves, [moved.getRect()])
        page.close()
        ov.close()


if __name__ == '__main__':
    unittest.main()
