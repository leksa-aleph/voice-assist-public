"""First-render home page. No model, audio, or other-page imports."""
from __future__ import annotations

import time

from PyQt6.QtCore import QPointF, QRectF, QTimer, Qt
from PyQt6.QtGui import QFont, QFontMetricsF, QPainter
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ui.orb import Orb, SourceChip
from ui.theme import FG, FG_DIM, RED, font, qc, white
from ui.time_text import clock_text
from ui.widgets import AA, AvatarStrip, FadeLabel


def _hcenter(widget: QWidget) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addStretch(1)
    lay.addWidget(widget)
    lay.addStretch(1)
    return lay


class HomeStatus(FadeLabel):
    """The listening label and the recording clock each have their own centre."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recording = False
        self._started = None
        self._time_font = font(12, QFont.Weight.DemiBold)
        self._time_font.setFeature(QFont.Tag('tnum'), 1)
        self._badge = self.anim(0., 12)
        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self.update)
        self.setFixedHeight(self.height() + 28)

    def set_recording(self, active: bool, started=None):
        self.recording = active
        if active:
            self._started = time.monotonic() if started is None else started
        if active and self.isVisible():
            self._tick.start()
        else:
            self._tick.stop()
        self._badge.set(1. if active else 0.)
        tip = 'Аудио сохраняется' if active else ''
        self.setToolTip(tip)
        self.setAccessibleDescription(tip)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not active)
        self.kick()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self.recording:
            self._tick.start()

    def hideEvent(self, event):
        self._tick.stop()
        super().hideEvent(event)

    def label_rect(self):
        return QRectF(self.rect()).adjusted(0, 0, 0, -28)

    def paintEvent(self, event):
        super().paintEvent(event)
        v = self._badge.value
        if v < .01 or self._started is None:
            return
        p = QPainter(self)
        p.setRenderHint(AA)
        p.setFont(self._time_font)
        p.setOpacity(v)
        value = clock_text((time.monotonic() - self._started)*1000)
        ink = QFontMetricsF(self._time_font).tightBoundingRect(value)
        cx, cy = self.width()/2, self.height() - 14 + (1-v)*4
        # Align the dot to the visible digit bounds, not the typographic line box.
        content_w = 6 + 7 + ink.width()
        left = cx - content_w/2
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(white(.055))
        p.drawRoundedRect(QRectF(left-11, cy-11, content_w+22, 22), 11, 11)
        p.setBrush(qc(RED))
        p.drawEllipse(QPointF(left + 3, cy), 3, 3)
        p.setPen(qc(FG))
        p.drawText(QPointF(left + 13 - ink.left(), cy - ink.center().y()), value)
        p.end()


class HomePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 6, 14, 6)
        lay.setSpacing(0)

        self.members = AvatarStrip(16)
        self.members.setVisible(False)
        lay.addWidget(self.members)
        lay.addStretch(2)

        self.orb = Orb()
        lay.addLayout(_hcenter(self.orb))
        self.status = HomeStatus('', size=15, color=FG_DIM, weight=QFont.Weight.DemiBold,
                                display=True)
        lay.addSpacing(-8)  # room for the centred secondary action above the label
        lay.addWidget(self.status)
        lay.addStretch(3)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.mic_chip = SourceChip('mic', 'Микрофон')
        self.sys_chip = SourceChip('speaker', 'Приложение')
        self.bot_chip = SourceChip('headphones', 'Discord-бот')
        for c in (self.mic_chip, self.sys_chip, self.bot_chip):
            row.addStretch(1)
            row.addWidget(c)
        row.addStretch(1)
        lay.addLayout(row)
