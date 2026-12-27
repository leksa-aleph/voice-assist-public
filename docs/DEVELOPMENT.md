# Сборка Voice Assist 1.1 под Windows

Используются Windows 11 x64, Python 3.12, Node.js 24.20.0, PyInstaller 6.22.3 и Inno Setup 6. Исходный архив не содержит весов моделей и исполняемых файлов.

## Запуск

1. Из полной установки этой же версии со всеми компонентами скопируйте `_internal\models` и `_internal\runtime` рядом с `app.py`. В результате должны существовать `models\onnx\gigaam-v4` и `runtime\nemo\bin\nemo-speech.exe`. Для сборки нужны обе версии кодировщика и папка translate.
2. Запустите `install.bat`. Он создаст окружение venv и проверит зависимости.
3. Для Discord выполните `npm ci --ignore-scripts` в папке discord_bridge. Вернитесь в корень проекта.
4. Запустите `run.bat`. Используется обычный профиль Voice Assist. Закройте установленную программу перед запуском из исходников.

## Загрузка распознавания

В Windows GigaAM загружается в отдельном дочернем процессе. Аудиопотоки, запись и интерфейс остаются в основном. Для обмена распознанными фразами и аудио используется локальный канал multiprocessing.Pipe. Одна очередь обслуживает пакеты распознавания последовательно. Установка моделей не должна открывать микрофон.

## Проверки

```powershell
venv\Scripts\python.exe -m unittest discover -s tests
venv\Scripts\python.exe app.py --selftest
```

Отчёт самопроверки находится в `%TEMP%\voice-assist-selftest.txt`. Для проверки записи с приложением сравните начальную и конечную фразы, длительность и число отсчётов в FLAC. Повторите с выключенной историей, при позднем появлении источника и при остановке во время загрузки.

## Установщики

Положите официальный Node.js и текст его лицензии в discord_bridge под именами node.exe и LICENSE.node.txt. Сохраните структуру папок и лицензии NeMo-Speech.cpp. Выполните из корня проекта, добавив ISCC в PATH.

```powershell
venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
venv\Scripts\python.exe -m PyInstaller voice-assist.spec --noconfirm
ISCC installer\voice-assist.iss
ISCC /DVariant=ru installer\voice-assist.iss
```

Результат появится в `installer\output`. Вариант ru исключает переводчик. Перед распространением проверьте оба варианта в чистой Windows. При ошибках длинных путей используйте короткий путь к каталогу исходников.

## Подготовка GigaAM v4

Для запуска из исходников нужны
`model.safetensors`, `e2e_tokenizer.model` и `LICENSE` из [ревизии ai-sage](https://huggingface.co/ai-sage/GigaAM-v4/tree/9fe3ebf50c9e0cce5eed60d546938632238b6a96),
а также `rnnt/v4_rnnt_encoder.int8.onnx` и `rnnt/v4_rnnt_mel.npz` из
[конвертации ai-babai](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/b383b237364db47ff2e0682cde51be5396c97b7b).
Для DirectML передайте `rnnt/fp16/v4_rnnt_encoder.onnx` из той же ревизии
через `--fp16`.

    python -m pip install onnx safetensors sentencepiece
    python tools\prepare_gigaam_v4.py путь-к-ai-sage путь-к-rnnt --fp16 путь-к-fp16-onnx

Остальные модели и библиотеки перечислены в [уведомлениях](THIRD_PARTY_NOTICES.md). Для разделения голосов используется неизменённый файл NVIDIA с SHA-256 `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`. Скрипты экспорта старых версий в tools/bench не входят в процесс сборки 1.1.
