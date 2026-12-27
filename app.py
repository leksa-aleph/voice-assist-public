"""
Voice Assist - живые субтитры русской речи для слабослышащих.

Точка входа: логирование, Qt, главное окно, оверлей и трей.
Интерфейс - в пакете ui, распознавание - engine.py, Discord-бот - discord_bot.py.
"""
from __future__ import annotations

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()

import os
import platform
import sys
import time

if platform.system() == 'Linux':
    # на Wayland прозрачный оверлей поверх окон не работает
    os.environ.setdefault('QT_QPA_PLATFORM', 'xcb')

# BLAS в numpy по умолчанию заводит потоки на все ядра и держит их
# в холостом ожидании - ровно та беда, из-за которой старая версия
# грузила процессор. Наши матрицы маленькие, им хватает одного потока.
# Действует, только если задано до первого import numpy.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QSystemTrayIcon

import version
from paths import resource_path
from logging_setup import setup_logging
from ui import theme


def main(*, on_ready=None, entry_time=None):
    if '--selftest' in sys.argv:
        import selftest
        sys.exit(selftest.run())
    started = entry_time if entry_time is not None else time.perf_counter()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    if platform.system() == 'Windows':
        import ctypes
        app_id = 'VoiceAssist.Desktop'
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)

    app = QApplication(sys.argv)
    icon_path = resource_path('installer/icon.ico')
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setApplicationName('voice-transcriber')
    app.setApplicationDisplayName('Voice Assist')
    app.setApplicationVersion(version.TAG)
    app.setQuitOnLastWindowClosed(False)
    theme.init_fonts()
    app.setFont(theme.font(13))

    # окно импортируем после QApplication: виджетам нужен экран
    from ui.window import MainWindow, Tray

    first_paint = []
    window = MainWindow(defer_services=True, on_first_paint=first_paint.append)
    log_opened = False

    def open_log_once():
        nonlocal log_opened
        if not log_opened:
            log_opened = True
            log_file = setup_logging()
            print(f'Лог: {log_file}')

    def finish_first_start():
        open_log_once()
        import overlay
        window.set_overlay(overlay.OverlayWindow())
        if QSystemTrayIcon.isSystemTrayAvailable():
            Tray(window, app)
        else:
            print('Системный трей недоступен.', file=sys.stderr)
        painted = (first_paint[0] - started) * 1000 if first_paint else float('nan')
        print(f'Запуск: первый кадр {painted:.0f} мс, интерфейс готов {(time.perf_counter() - started) * 1000:.0f} мс')
        if on_ready is not None:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: on_ready(window, app))

    def boot_failed(detail):
        open_log_once()
        print(detail, file=sys.stderr)

    window.services_ready.connect(finish_first_start)
    window.boot_failed.connect(boot_failed)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
