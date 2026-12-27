"""Главная кнопка и круглые кнопки источников."""
from __future__ import annotations

import math
import time
from typing import Optional

from PyQt6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from PyQt6.QtWidgets import QPushButton

from engine_state import EngineState
from ui import icons
from ui.theme import (
    ACCENT, BG1, BG2, BG3, FG, FG_DIM, FG_FAINT, PRIMARY, RED,
    ease_out, font, mix, qc, white,
)
from ui.widgets import AA, AWidget, elide

RING_COLORS = {
    EngineState.IDLE: white(0.0),
    EngineState.LOADING: white(0.0),
    EngineState.READY: white(0.16),
    EngineState.STARTING: white(0.12),
    EngineState.RUNNING: qc(ACCENT, 0.85),
    EngineState.ERROR: qc(RED, 0.7),
}


class AudioOnlyAction(QPushButton):
    """A quiet inline action that unfolds vertically from the orb's rim."""

    WIDTH = 128
    HEIGHT = 46
    PILL_WIDTH = 112.0
    PILL_TOP = 12.0
    PILL_HEIGHT = 25.0

    def __init__(self, parent):
        super().__init__('Только звук', parent)
        self.setObjectName('audio_only_action')
        self.setAccessibleDescription('Записать выбранные источники без распознавания')
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFont(font(12, QFont.Weight.Medium))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # No create/destroy, relayout or background animation in the idle state.
        self._revealed = False
        self._p = 0.0
        self._h = 0.0
        self._down = 0.0
        self._reveal = self._anim(self._set_reveal)
        self._hover_anim = self._anim(self._set_hover_level)
        self._press_anim = self._anim(self._set_press_level)
        self._reveal.finished.connect(self._transition_done)
        self.pressed.connect(lambda: self._set_press(True))
        self.released.connect(lambda: self._set_press(False))
        self.hide()

    def _anim(self, slot):
        a = QVariantAnimation(self)
        a.valueChanged.connect(slot)
        return a

    @staticmethod
    def _run_anim(anim, start, end, duration, curve):
        anim.stop()
        anim.setDuration(duration)
        anim.setEasingCurve(QEasingCurve(curve))
        anim.setStartValue(start)
        anim.setEndValue(end)
        anim.start()

    def _set_reveal(self, value):
        self._p = float(value)
        self.update()

    def _set_hover_level(self, value):
        self._h = float(value)
        self.update()

    def _set_press_level(self, value):
        self._down = float(value)
        self.update()

    def _set_press(self, pressed):
        self._run_anim(self._press_anim, self._down, float(pressed), 75,
                       QEasingCurve.Type.OutCubic)

    def _highlight(self):
        target = self.underMouse() or self.hasFocus()
        self._run_anim(self._hover_anim, self._h, float(target), 125,
                       QEasingCurve.Type.OutCubic)

    def reveal(self, shown, *, immediate=False):
        shown = bool(shown)
        if shown == self._revealed and not immediate:
            return
        self._revealed = shown
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not shown)
        if immediate:
            self._reveal.stop()
            self._p = float(shown)
            self.setVisible(shown)
            return
        if shown:
            self.show()
        self._run_anim(self._reveal, self._p, float(shown),
                       max(65, int((300 if shown else 215) * abs(float(shown) - self._p))),
                       QEasingCurve.Type.Linear)

    def _transition_done(self):
        if not self._revealed:
            self.hide()

    def enterEvent(self, e):
        super().enterEvent(e)
        self._highlight()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._highlight()

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self._highlight()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self._highlight()

    @staticmethod
    def _phase(value, start, end):
        t = max(0.0, min(1.0, (value - start) / (end - start)))
        return t * t * (3 - 2 * t)

    def _shape(self):
        travel = self._phase(self._p, 0, .78)
        spread = self._phase(self._p, .17, .93)
        w = 7.0 + (self.PILL_WIDTH - 7.0) * spread
        h = 7.0 + (self.PILL_HEIGHT - 7.0) * self._phase(self._p, .04, .78)
        x = (self.width() - w) * .5
        y = .9 + (self.PILL_TOP - .9) * travel + 1.25 * self._down
        return QRectF(x, y, w, h)

    def hitButton(self, pos):
        return self._revealed and self._p > .58 and self._shape().adjusted(-2, -2, 2, 2).contains(QPointF(pos))

    def paintEvent(self, event):
        if self._p < .002:
            return
        p = QPainter(self)
        p.setRenderHint(AA)
        box = self._shape()
        cx = box.center().x()
        alive = self._phase(self._p, 0, .22)
        neck = self._phase(self._p, .02, .28) * (1 - self._phase(self._p, .43, .84))
        face = mix(qc(BG1), qc(BG3), .25 + .26 * self._h)
        rim = mix(white(.18), qc(PRIMARY, .55), .34 + .43 * self._h)

        # The initial seed is at the rim, then travels down and unfurls as the
        # word appears. A short-lived neck only exists during that movement.
        if neck > .004:
            p.save()
            p.setOpacity(.58 * neck)
            p.setPen(QPen(rim, 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(cx, 0), QPointF(cx, box.top() + 3))
            p.restore()
        p.setOpacity(alive)
        p.setPen(QPen(rim, 1.0))
        p.setBrush(face)
        p.drawRoundedRect(box, box.height() * .5, box.height() * .5)

        icon_size, gap = 13.0, 7.0
        ink = QFontMetricsF(self.font()).tightBoundingRect(self.text())
        content_width = icon_size + gap + ink.width()
        label = self._phase(self._p, .47, .96) * self._phase(
            box.width(), content_width + 4, content_width + 15)
        if label > .003:
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(box, box.height() * .5, box.height() * .5)
            p.setClipPath(clip)
            p.setOpacity(label)
            p.setFont(self.font())
            text_color = mix(qc(FG_DIM), qc(FG), .76 + .22 * self._h)
            icon_color = mix(qc(FG_FAINT), qc(PRIMARY), .74 + .24 * self._h)
            left = cx - content_width * .5
            cy = box.center().y()
            icons.draw(p, 'waves', QRectF(left, cy - icon_size * .5, icon_size, icon_size),
                       icon_color, stroke=1.7)
            p.setPen(text_color)
            p.drawText(QPointF(left + icon_size + gap - ink.left(), cy - ink.center().y()), self.text())
            p.restore()
        p.end()


class Orb(AWidget):
    """
    Клик - старт/стоп (или загрузка, если моделей нет).
    Удержание - выгрузка моделей: по кольцу набегает красная дуга,
    отпустил раньше - ничего не случилось.
    Всё рисуется в радиусе R + 26, виджет больше с запасом.
    """
    clicked = pyqtSignal()
    long_pressed = pyqtSignal()
    audio_only_requested = pyqtSignal()

    HOLD_DELAY = 0.30
    HOLD_TIME = 0.90
    R = 64

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(360, 240)
        self.setMouseTracking(True)
        self.state = EngineState.IDLE
        self._from = QColor(RING_COLORS[self.state])
        self._to = QColor(RING_COLORS[self.state])
        self.ct = self.anim(1.0, 6)
        self.h = self.anim(0, 12)
        self.pr = self.anim(0, 24)
        self.progress = self.anim(0, 6)
        self.run = self.anim(0, 5)
        self.loading = self.anim(0, 6)
        self.err = self.anim(0, 6)
        self.level = self.anim(0, 14)
        self.slow = self.anim(0, 3)
        self.shake = self.spring(0, 900, 14)
        self._t = 0.0
        self._ripples: list[float] = []
        self._hold_t0: Optional[float] = None
        self._hold = 0.0
        self._hold_fired = False

        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName('Начать или остановить субтитры')
        self._within = False
        self._reveal_audio = False
        self._keyboard_reveal_audio = False
        action = self.audio_action = AudioOnlyAction(self)
        action.setGeometry((self.width() - action.WIDTH) // 2,
                           self.height() // 2 + self.R + 7,
                           action.WIDTH, action.HEIGHT)
        action.clicked.connect(self._request_audio_only)
        from PyQt6.QtWidgets import QApplication
        QApplication.instance().focusChanged.connect(self._action_focus_changed)

    def _action_focus_changed(self, _old, _new):
        self._sync_audio_action()

    def _sync_audio_action(self):
        permitted = self.state in (EngineState.IDLE, EngineState.LOADING, EngineState.READY, EngineState.ERROR)
        visible = ((self._within and self._reveal_audio)
                   or (self._keyboard_reveal_audio and self.hasFocus()) or self.audio_action.hasFocus())
        self.audio_action.reveal(permitted and visible)

    def _request_audio_only(self):
        if self.state in (EngineState.IDLE, EngineState.LOADING, EngineState.READY, EngineState.ERROR):
            self.audio_only_requested.emit()

    def focusInEvent(self, e):
        self._keyboard_reveal_audio = e.reason() in (Qt.FocusReason.TabFocusReason,
                                                   Qt.FocusReason.BacktabFocusReason,
                                                   Qt.FocusReason.ShortcutFocusReason)
        super().focusInEvent(e)
        self._sync_audio_action()

    def focusOutEvent(self, e):
        self._keyboard_reveal_audio = False
        super().focusOutEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not e.isAutoRepeat():
                self.clicked.emit()
            e.accept()
            return
        super().keyPressEvent(e)


    # ---------- API ----------

    def set_state(self, state: EngineState):
        prev = self.state
        self.state = state
        self._sync_audio_action()
        self._from = mix(self._from, self._to, self.ct.value)
        self._to = QColor(RING_COLORS.get(state, white(0.1)))
        self.ct.set(0.0, instant=True)
        self.ct.set(1.0)
        self.run.set(1.0 if state == EngineState.RUNNING else 0.0)
        self.loading.set(1.0 if state == EngineState.LOADING else 0.0)
        self.err.set(1.0 if state == EngineState.ERROR else 0.0)
        if state == EngineState.LOADING and prev != EngineState.LOADING:
            self.progress.set(0.0, instant=True)
        if state == EngineState.ERROR and prev != EngineState.ERROR:
            self.shake.vel = 300.0
        if state == EngineState.RUNNING and prev != state:
            self._ripples.append(self._t)
        # медленное «дыхание» во время записи - 30 к/с хватает
        self.idle_fps = 30.0
        self.kick()

    def set_progress(self, done: int, total: int):
        self.progress.set(max(0.0, min(1.0, done / max(1, total))))
        self.kick()

    def set_levels(self, sys_level: float, mic_level: float):
        v = max(sys_level, mic_level * 0.85)
        if abs(v - self.level.target) > 0.01:
            self.level.set(v)
            self.slow.set(v)
            self.kick()

    # ---------- ввод ----------

    def hover_changed(self, inside):
        self._within = inside
        if not inside:
            self._reveal_audio = False
            self._set_hover(False)
        self._sync_audio_action()

    def mouseMoveEvent(self, e):
        pos = e.position()
        on = self._inside(pos)
        action = self.audio_action
        corridor = (abs(pos.x() - self.width() * .5) <= action.WIDTH * .5 + 6
                    and action.y() - 17 <= pos.y() <= action.y() + action.height())
        self._within = True
        self._reveal_audio = on or (self._reveal_audio and corridor)
        self._sync_audio_action()
        self._set_hover(on)

    def _set_hover(self, on):
        if bool(self.h.target) == on:
            return
        self.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)
        self.h.set(float(on))
        self.kick()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._inside(e.position()):
            self.pr.set(1.0)
            self._hold_t0 = time.perf_counter()
            self._hold_fired = False
            self.kick()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.pr.set(0.0)
        had_press = self._hold_t0 is not None
        fired = self._hold_fired
        held = self._hold
        self._hold_t0 = None
        self._hold = 0.0
        self.kick()
        if had_press and not fired and held < 0.05 and self._inside(e.position()):
            self._ripples.append(self._t)
            self.clicked.emit()

    def _inside(self, pos: QPointF) -> bool:
        d = pos - QPointF(self.width() / 2, self.height() / 2)
        return math.hypot(d.x(), d.y()) < self.R + 10

    # ---------- кадры ----------

    def continuous(self) -> bool:
        # в тишине кнопка неподвижна и не стоит процессору ни кадра;
        # шевелится, только когда слышит звук
        heard = self.state == EngineState.RUNNING and max(self.level.value, self.slow.value) > 0.02
        return (self.state in (EngineState.LOADING, EngineState.STARTING) or heard
                or bool(self._ripples) or self._hold_t0 is not None)

    def on_frame(self, dt):
        self._t += dt
        if self._hold_t0 is not None and not self._hold_fired:
            el = time.perf_counter() - self._hold_t0
            self._hold = max(0.0, min(1.0, (el - self.HOLD_DELAY) / self.HOLD_TIME))
            if self._hold >= 1.0:
                self._hold_fired = True
                self._hold = 0.0
                self.shake.vel = -240.0
                self.long_pressed.emit()
        self._ripples = [r for r in self._ripples if self._t - r < 0.8]
        return super().on_frame(dt)

    # ---------- рисование ----------

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(AA)
        c = QPointF(self.width() / 2 + self.shake.value * 0.05, self.height() / 2)
        R = self.R * (1 + 0.02 * self.h.value - 0.035 * self.pr.value)
        ring = mix(self._from, self._to, self.ct.value)
        run = self.run.value
        lvl = self.level.value
        ring_r = R + 7

        # дыхание под звук: два тонких кольца, второе запаздывает
        if run > 0.01:
            for val, a in ((self.level.value, 0.30), (self.slow.value, 0.14)):
                rr = ring_r + 3 + 15 * val
                p.setPen(QPen(qc(ACCENT, a * run * (0.35 + 0.65 * val)), 1.2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, rr, rr)

        for r0 in self._ripples:
            k = (self._t - r0) / 0.8
            rr = ring_r + 18 * ease_out(k)
            p.setPen(QPen(white(0.16 * (1 - k)), 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, rr, rr)

        # кольцо состояния
        p.setBrush(Qt.BrushStyle.NoBrush)
        if ring.alphaF() > 0.01:
            p.setPen(QPen(ring, 1.5))
            p.drawEllipse(c, ring_r, ring_r)
        lo = self.loading.value
        if lo > 0.01:
            rect = QRectF(c.x() - ring_r, c.y() - ring_r, 2 * ring_r, 2 * ring_r)
            p.setPen(QPen(white(0.06 * lo), 1.5))
            p.drawEllipse(c, ring_r, ring_r)
            span = self.progress.value * 360
            if span > 0.5:
                p.setPen(QPen(white(0.75 * lo), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawArc(rect, 90 * 16, -int(span * 16))
        if self._hold > 0.001:
            rect = QRectF(c.x() - ring_r, c.y() - ring_r, 2 * ring_r, 2 * ring_r)
            p.setPen(QPen(qc(RED, 0.95), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(rect, 90 * 16, -int(self._hold * 360 * 16))

        # тело
        p.setPen(QPen(white(0.07 + 0.05 * self.h.value), 1))
        p.setBrush(mix(qc(BG1), qc(BG2), 0.4 + 0.6 * self.h.value))
        p.drawEllipse(c, R, R)

        self._paint_icon(p, c, R, lvl)
        p.end()

    def _paint_icon(self, p: QPainter, c: QPointF, R: float, lvl: float):
        run = self.run.value
        h = self.h.value
        err = self.err.value
        t = self._t

        pw = (1 - run) * (1 - err)
        if pw > 0.01:
            if self.state in (EngineState.LOADING, EngineState.STARTING):
                ic = white(0.35 + 0.25 * (0.5 + 0.5 * math.sin(t * 3.5)))
            elif self.state == EngineState.IDLE:
                ic = mix(FG_DIM, FG, h)
            else:
                ic = mix(qc(FG, 0.85), qc('#FFFFFF'), h)
            ic.setAlphaF(ic.alphaF() * pw)
            r = R * 0.28
            p.setPen(QPen(ic, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            rect = QRectF(c.x() - r, c.y() - r + 2, 2 * r, 2 * r)
            path = QPainterPath()
            path.arcMoveTo(rect, 120)
            path.arcTo(rect, 120, 300)
            p.drawPath(path)
            p.drawLine(QPointF(c.x(), c.y() - r * 1.2 + 2), QPointF(c.x(), c.y() - r * 0.2 + 2))

        if err > 0.01:
            s = R * 0.55
            icons.draw(p, 'refresh', QRectF(c.x() - s / 2, c.y() - s / 2, s, s),
                       mix(qc(RED, 0.85), qc(RED), h), err, stroke=1.8)

        if run > 0.01:
            # Morph the three bars into a single stop symbol. No cross-faded
            # double outline or partially transparent bars behind the square.
            k_hover = ease_out(h)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qc(FG, .94 * run))
            for i in range(3):
                phase = t * (3.2 + i * .7) + i * 1.9
                amp = .3 + .7 * (.5 + .5 * math.sin(phase)) * min(1., lvl * 1.5)
                if i != 1:
                    amp *= .7
                height = (6 + 22 * amp) * (1 - k_hover) + 21 * k_hover
                width = 4 + 17 * k_hover
                cx = c.x() + (i - 1) * 9 * (1 - k_hover)
                r = 2 + 3.5*k_hover
                if k_hover > .995 and i != 1:
                    continue
                p.drawRoundedRect(QRectF(cx-width/2, c.y()-height/2, width, height), r, r)


class SourceChip(AWidget):
    """
    Круглая кнопка источника. Пунктир - не выбран или сейчас не виден,
    сплошная граница - выбран, тонкое кольцо акцента - идёт звук.
    """
    clicked = pyqtSignal()

    def __init__(self, icon_name: str, placeholder: str, accent: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.setFixedSize(112, 104)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.icon_name = icon_name
        self.placeholder = placeholder
        self.status = 'empty'
        self.name = ''
        self.h = self.anim(0, 14)
        self.pr = self.anim(0, 24)
        self.level = self.anim(0, 14)
        self.ok = self.anim(0, 8)
        self.act = self.anim(0, 6)
        self.bounce = self.spring(0, 520, 16)
        self._t = 0.0

    def nudge(self):
        """Подпрыгнуть: «выбери меня»."""
        self.bounce.vel = -220.0
        self.kick()

    def set_status(self, status: str, name: str = ''):
        self.status = status
        self.name = name
        self.ok.set(1.0 if status == 'ok' else 0.0)
        self.kick()

    def set_active(self, on: bool):
        self.act.set(1.0 if on else 0.0)
        self.kick()

    def set_level(self, v: float):
        if abs(v - self.level.target) > 0.01:
            self.level.set(v)
            self.kick()

    def on_frame(self, dt):
        self._t += dt
        return super().on_frame(dt)

    def hover_changed(self, inside):
        self.h.set(1.0 if inside else 0.0)
        self.kick()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.pr.set(1.0)
            self.kick()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.pr.set(0.0)
            self.kick()
            if self.rect().contains(e.position().toPoint()):
                self.clicked.emit()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(AA)
        h = self.h.value
        c = QPointF(self.width() / 2, 40 + self.bounce.value * 0.03)
        r = 26 * (1 + 0.03 * h - 0.05 * self.pr.value)
        ok = self.ok.value
        act = self.act.value
        lvl = self.level.value

        if act > 0.01:
            p.setPen(QPen(qc(ACCENT, act * (0.25 + 0.7 * lvl)), 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r + 5, r + 5)

        p.setBrush(mix(qc(BG1), qc(BG2), 0.3 + 0.7 * h))
        if ok > 0.5:
            p.setPen(QPen(white(0.13 + 0.07 * h), 1))
        else:
            pen = QPen(white(0.16 + 0.08 * h), 1.1, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
            pen.setDashPattern([2.2, 3.0])
            p.setPen(pen)
        p.drawEllipse(c, r, r)

        if self.status == 'empty':
            ic = mix(FG_FAINT, FG_DIM, h)
        elif self.status == 'waiting':
            ic = mix(FG_DIM, FG, h * 0.5)
        else:
            ic = mix(qc(FG, 0.9), qc('#FFFFFF'), h)
        s = 22
        icons.draw(p, self.icon_name, QRectF(c.x() - s / 2, c.y() - s / 2, s, s), ic, stroke=1.8)

        if self.status == 'empty':
            bc = QPointF(c.x() + r * 0.72, c.y() + r * 0.72)
            p.setPen(QPen(white(0.08), 1))
            p.setBrush(mix(qc(BG2), qc(BG3), h))
            p.drawEllipse(bc, 8, 8)
            icons.draw(p, 'plus', QRectF(bc.x() - 5.5, bc.y() - 5.5, 11, 11), mix(FG_DIM, FG, h), stroke=2.2)

        f = font(11.5, QFont.Weight.Normal)
        p.setFont(f)
        label = self.name or self.placeholder
        col = mix(qc(FG_DIM if self.status == 'ok' else FG_FAINT), qc(FG), h * 0.7)
        p.setPen(col)
        p.drawText(QRectF(4, 76, self.width() - 8, 20), Qt.AlignmentFlag.AlignCenter,
                   elide(label, f, self.width() - 10))
        p.end()
