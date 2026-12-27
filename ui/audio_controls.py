"""History controls in the same visual language as the dock and source picker."""
from __future__ import annotations

from PyQt6.QtCore import (
    QAbstractAnimation, QEasingCurve, QPoint, QPointF, QRect, QRectF, Qt, QTimer, QVariantAnimation, pyqtSignal,
)
from PyQt6.QtGui import QCursor, QFont, QFontMetricsF, QPainter, QPen
from PyQt6.QtWidgets import (
    QButtonGroup, QComboBox, QHBoxLayout, QPushButton, QSizePolicy, QSlider,
)

from ui import icons
from ui.theme import BG0, FG, FG_DIM, FG_FAINT, PRIMARY, font, mix, qc, white
from ui.time_text import clock_text
from ui.waveform import Waveforms
from ui.widgets import AA, AWidget, Popover

CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
POINTER = Qt.CursorShape.PointingHandCursor


def _ani(widget, ms=145):
    anim = QVariantAnimation(widget)
    anim.setDuration(ms)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.valueChanged.connect(lambda _v: widget.update())
    return anim


def _animate(anim, on):
    anim.setDirection(QAbstractAnimation.Direction.Forward if on else QAbstractAnimation.Direction.Backward)
    if anim.state() != QAbstractAnimation.State.Running:
        anim.start()


class FormatMenu(Popover):
    """The same popover as the source list, also operable with the keyboard."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setCursor(POINTER)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._previous_cursor = QCursor.pos()
        self._pointer_timer = QTimer(self)
        self._pointer_timer.timeout.connect(self._watch_pointer)
        self._pointer_timer.start(25)

    def _pointer_contains(self, pos):
        tolerance = 8
        button = self.parentWidget()
        trigger = QRect(button.mapToGlobal(QPoint()), button.size())
        local_panel = self._panel().toRect()
        panel = QRect(self.mapToGlobal(local_panel.topLeft()), local_panel.size())
        # The trigger and the panel overlap horizontally. Bridge only this
        # overlap, rather than retaining an invisible menu-sized strip above it.
        left, right = max(trigger.left(), panel.left()), min(trigger.right(), panel.right())
        top = min(trigger.bottom(), panel.bottom())
        bottom = max(trigger.top(), panel.top())
        bridge = QRect(QPoint(left, top), QPoint(right, bottom))
        for rect in (trigger, panel, bridge):
            if rect.isValid() and rect.adjusted(-tolerance, -tolerance, tolerance, tolerance).contains(pos):
                return True
        return False

    def _watch_pointer(self):
        if not self.isVisible() or self._closing:
            return
        pos = QCursor.pos()
        if pos == self._previous_cursor:
            return
        self._previous_cursor = pos
        if not self._pointer_contains(pos):
            self._start_close()

    def mousePressEvent(self, e):
        if not self._panel().contains(e.position()):
            self._start_close()
            e.accept()
            return
        super().mousePressEvent(e)

    def keyPressEvent(self, e):
        if self._closing:
            e.accept()
            return
        key = e.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = -1 if key == Qt.Key.Key_Up else 1
            self._hover = (self._hover + step) % len(self.items)
            self.hl.set(self._hover)
            from ui.anim import clock
            clock().wake(self)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self._hover >= 0 and not self.items[self._hover].get('disabled'):
                self.picked.emit(self.items[self._hover])
            self._start_close()
        else:
            super().keyPressEvent(e)


class AudioFormatBox(QComboBox):
    OPTIONS = (
        ('flac', 'FLAC', 'Без потерь, компактно', 'waves'),
        ('wav', 'WAV · без сжатия', 'Без сжатия, крупные файлы', 'file'),
        ('opus-voice', 'Opus · голос (с потерями)', 'Для речи, с потерями', 'mic'),
    )

    def __init__(self, current, parent=None):
        super().__init__(parent)
        self.setAccessibleName('Формат сохраняемого аудио')
        self.setFixedSize(94, 32)
        self.setCursor(POINTER)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._hover = _ani(self)
        self._menu = None
        for key, label, *_ in self.OPTIONS:
            self.addItem(label, key)
        self.setCurrentIndex(max(0, self.findData(current)))

    def enterEvent(self, e):
        super().enterEvent(e)
        _animate(self._hover, True)

    def leaveEvent(self, e):
        super().leaveEvent(e)
        _animate(self._hover, False)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.pos()):
            self.showPopup()

    def wheelEvent(self, e):
        # A scroll in the list must not silently change the next recording's codec.
        e.ignore()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Space, Qt.Key.Key_Enter, Qt.Key.Key_Return, Qt.Key.Key_F4):
            self.showPopup()
        else:
            super().keyPressEvent(e)

    def showPopup(self):
        if self._menu is not None or not self.isEnabled():
            return
        items = [dict(id=k, text=label.split(' · ')[0], sub=hint, icon=icon)
                 for k, label, hint, icon in self.OPTIONS]
        panel = FormatMenu(items, self.currentData(), width=258, parent=self)
        self._menu = panel
        panel.picked.connect(lambda item: self.setCurrentIndex(self.findData(item['id'])))
        panel.destroyed.connect(self._closed)
        panel.popup_at(self.mapToGlobal(QPoint(self.width() - 258, self.height() + 5)))
        panel.setFocus(Qt.FocusReason.PopupFocusReason)
        self.update()

    def _closed(self):
        self._menu = None
        self.update()

    def hidePopup(self):
        if self._menu:
            self._menu._start_close()
        super().hidePopup()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(AA)
        if not self.isEnabled():
            p.setOpacity(.44)
        v = self._hover.currentValue() or 0.0
        r = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        p.setBrush(qc(PRIMARY, .135 + .065 * v))
        p.setPen(QPen(qc(PRIMARY, .58), 1) if self.hasFocus() or self._menu else Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, 14.5, 14.5)
        p.setFont(font(13, QFont.Weight.DemiBold))
        p.setPen(qc(PRIMARY))
        p.drawText(r.adjusted(4, 0, -16, 0), CENTER, self.currentText().split(' · ')[0])
        icons.draw(p, 'chevron-down', QRectF(r.right() - 25, r.center().y() - 7, 14, 14), PRIMARY)
        p.end()


class AudioAction(QPushButton):
    """Native button semantics and keyboard handling, with Voice Assist's own paint."""
    def __init__(self, text='', glyph='', *, tone='quiet', size=34, hint='', parent=None):
        super().__init__(text, parent)
        self.glyph, self.tone = glyph, tone
        self._keyboard_focus = False
        self.setAutoDefault(False)
        self.setFixedHeight(size)
        self.setCursor(POINTER)
        self.setFont(font(13, QFont.Weight.DemiBold))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(size)
        self.setAccessibleName(hint or text)
        self.setToolTip(hint)
        self._hover = _ani(self)
        self._press = _ani(self, 85)
        self.pressed.connect(lambda: _animate(self._press, True))
        self.released.connect(lambda: _animate(self._press, False))

    def enterEvent(self, e):
        super().enterEvent(e)
        _animate(self._hover, True)

    def leaveEvent(self, e):
        super().leaveEvent(e)
        _animate(self._hover, False)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self._keyboard_focus = e.reason() in (
            Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(AA)
        p.setFont(self.font())
        if not self.isEnabled():
            p.setOpacity(.43)
        h = self._hover.currentValue() or 0.
        push = self._press.currentValue() or 0.
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        r.adjust(1.3 * push, 1.3 * push, -1.3 * push, -1.3 * push)
        fg = mix(FG_DIM, FG, .46 + .54*h)
        border = Qt.PenStyle.NoPen
        if self.tone == 'play':
            bg, fg = mix(PRIMARY, '#BBC3FF', h * .7), qc(BG0)
        elif self.tone == 'tint':
            bg, fg = qc(PRIMARY, .145 + .065*h), qc(PRIMARY)
        elif self.tone == 'tab':
            bg = white(.04*h if not self.isChecked() else 0)
            fg = qc(PRIMARY) if self.isChecked() else mix(FG_DIM, FG, h)
        elif self.tone == 'flat':
            bg, fg = white(.055*h), mix(FG_DIM, FG, h)
        else:
            bg, border = white(.03 + .04*h), QPen(white(.09 + .05*h), 1)
        p.setPen(border)
        p.setBrush(bg)
        p.drawRoundedRect(r, r.height()/2, r.height()/2)
        if self.hasFocus() and self._keyboard_focus:
            p.setPen(QPen(qc(PRIMARY, .85), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r.adjusted(.4, .4, -.4, -.4), r.height()/2, r.height()/2)
        text = self.text()
        icon_size = (19 if self.tone == 'play' else 16) if self.glyph else 0
        tw = QFontMetricsF(self.font()).horizontalAdvance(text)
        gap = 7 if text and icon_size else 0
        c = r.center()
        x = c.x() - (tw + gap + icon_size) / 2
        if self.glyph:
            if self.glyph in ('back10', 'ahead10'):
                self._skip_icon(p, c, fg, self.glyph == 'ahead10')
            else:
                col = qc(PRIMARY) if self.tone == 'quiet' else fg
                icons.draw(p, self.glyph, QRectF(x - (.8 if self.glyph == 'play' else 0),
                           c.y() - icon_size/2, icon_size, icon_size), col, stroke=1.9)
        if text:
            p.setPen(fg)
            p.drawText(QRectF(x + icon_size + gap - 1, r.top(), tw + 2, r.height()), CENTER, text)
        p.end()

    @staticmethod
    def _skip_icon(p, c, color, forward):
        p.save()
        p.translate(c.x(), c.y())
        if not forward:
            p.scale(-1, 1)
        p.setPen(QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(-9.5, -8.5, 19, 19), 90*16, 309*16)
        p.drawLine(QPointF(-1.2, -11.5), QPointF(1.8, -8.5))
        p.drawLine(QPointF(1.8, -8.5), QPointF(-1.2, -5.5))
        p.restore()
        p.setFont(font(9, QFont.Weight.Bold))
        p.setPen(color)
        p.drawText(QRectF(c.x() - 8, c.y() - 6.5, 16, 16), CENTER, '10')


class Versions(AWidget):
    """Don't offer an empty 'improved' version before it exists."""
    selected = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setFixedSize(210, 34)
        self._selection = self.spring(0, 360, 34)
        self._buttons = QButtonGroup(self)
        lay = QHBoxLayout(self)
        lay.setSpacing(0)
        lay.setContentsMargins(3, 3, 3, 3)
        for n, label in enumerate(('Исходная', 'Улучшенная')):
            b = AudioAction(label, tone='tab', size=28)
            b.setCheckable(True)
            self._buttons.addButton(b, n)
            lay.addWidget(b, 1)
        self._buttons.idClicked.connect(lambda n: self.selected.emit(bool(n)))
        self._buttons.button(0).setChecked(True)
        self._available = True
        self.sync(False, False)

    def sync(self, available, improved):
        if self._available != available:
            self._available = available
            for b in self._buttons.buttons():
                b.setVisible(available)
            self.update()
        n = int(bool(available and improved))
        if self._buttons.checkedId() != n:
            self._buttons.button(n).setChecked(True)
        if self._selection.target != n:
            self._selection.set(n)
            self.kick()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(AA)
        p.setPen(Qt.PenStyle.NoPen)
        r = QRectF(self.rect())
        if self._available:
            p.setBrush(white(.045))
            p.drawRoundedRect(r, 17, 17)
            p.setBrush(qc(PRIMARY, .18))
            w = (r.width()-6) / 2
            p.drawRoundedRect(QRectF(3 + w*self._selection.value, 3, w, 28), 14, 14)
        else:
            icons.draw(p, 'captions', QRectF(6, 8, 18, 18), FG_DIM)
            p.setFont(font(13, QFont.Weight.Medium))
            p.setPen(qc(FG_DIM))
            p.drawText(r.adjusted(32, 0, 0, 0), LEFT, 'Исходная расшифровка')
        p.end()


class Timeline(QSlider):
    """Absolute timeline. No seeking while dragging; commit once on release."""
    seek = pyqtSignal(int)

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setFixedHeight(46)
        self.setMinimumWidth(120)
        self.setAccessibleName('Позиция в записи')
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(POINTER)
        self.setRange(0, 0)
        self.setSingleStep(5000)
        self.setPageStep(10000)
        self._bars = ()
        self._preview = None
        self._appear = _ani(self, 240)
        self._hover = _ani(self)
        self._font = font(11.5, QFont.Weight.Medium)
        self._font.setFeature(QFont.Tag('tnum'), 1)
        self._wave = Waveforms(self)
        self._wave.changed.connect(self._set_bars)

    def set_track(self, path, ms):
        self._preview = None
        self.setSliderDown(False)
        self.setRange(0, ms)
        self.setValue(0)
        self._wave.request(path, ms, 58)
        self.update()

    def _set_bars(self, bars):
        self._bars = bars
        self._appear.stop()
        if bars:
            _animate(self._appear, True)
        self.update()

    def _ms(self, pos):
        t = min(1., max(0., (pos.x() - 6) / max(1, self.width() - 12)))
        return round(t * self.maximum())

    def enterEvent(self, e):
        _animate(self._hover, True)
        super().enterEvent(e)

    def leaveEvent(self, e):
        if not self.isSliderDown():
            self._preview = None
        _animate(self._hover, False)
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.setSliderDown(True)
            self._preview = self._ms(e.position())
            self.setSliderPosition(self._preview)
            self.update()

    def mouseMoveEvent(self, e):
        self._preview = self._ms(e.position())
        if self.isSliderDown():
            self.setSliderPosition(self._preview)
        self.update()

    def mouseReleaseEvent(self, e):
        if self.isSliderDown() and e.button() == Qt.MouseButton.LeftButton:
            ms = self._ms(e.position())
            self.setSliderPosition(ms)
            self.setSliderDown(False)
            self._preview = None
            self.seek.emit(ms)
            self.update()

    def keyPressEvent(self, e):
        before = self.value()
        super().keyPressEvent(e)
        if self.value() != before:
            self._preview = None
            self.seek.emit(self.value())

    def wheelEvent(self, e):
        e.ignore()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(AA)
        p.setPen(Qt.PenStyle.NoPen)
        x, y, w = 6., 15., self.width() - 12.
        vmax = max(1, self.maximum())
        cursor = x + w * self.value()/vmax
        hover = self._hover.currentValue() or 0.0
        intro = (self._appear.currentValue() or 0.) if self._bars else 0.
        if intro < .99:
            p.setBrush(qc(FG_DIM, (1-intro)*.43))
            p.drawRoundedRect(QRectF(x, y-1.5, w, 3), 1.5, 1.5)
            p.setBrush(qc(PRIMARY, 1-intro))
            p.drawRoundedRect(QRectF(x, y-1.5, cursor-x, 3), 1.5, 1.5)
        if self._bars:
            step = w / len(self._bars)
            bw = max(1.1, step*.61)
            future = mix(FG_FAINT, FG_DIM, .18 + hover*.25)
            p.setOpacity(intro)
            for i, a in enumerate(self._bars):
                cx = x + (i+.5)*step
                h = 3 + 18*intro*a**.72
                p.setBrush(qc(PRIMARY) if cx <= cursor else future)
                p.drawRoundedRect(QRectF(cx-bw/2, y-h/2, bw, h), bw/2, bw/2)
            p.setOpacity(1.)
        if self._preview is not None and not self.isSliderDown():
            px = x + w * self._preview/vmax
            p.setBrush(white(.65))
            p.drawRoundedRect(QRectF(px-1, y-11, 2, 22), 1, 1)
        p.setBrush(qc(PRIMARY))
        if intro > .5:
            p.drawRoundedRect(QRectF(cursor-1.45, y-12, 2.9, 24), 1.45, 1.45)
        else:
            radius = 4 + 1.3*hover
            p.drawEllipse(QPointF(cursor, y), radius, radius)
        p.setFont(self._font)
        r = QRectF(4, 28, self.width()-8, 17)
        p.setPen(qc(FG))
        p.drawText(r, LEFT, clock_text(self.value()))
        if self._preview is not None and not self.isSliderDown() and w >= 166:
            p.setPen(qc(PRIMARY))
            p.drawText(r, CENTER, clock_text(self._preview))
        p.setPen(qc(FG_DIM))
        p.drawText(r, RIGHT, clock_text(self.maximum()))
        if self.hasFocus() and not self.underMouse():
            p.setPen(QPen(qc(PRIMARY, .42), 1.))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(.5, .5, self.width()-1, 28), 6, 6)
        p.end()
