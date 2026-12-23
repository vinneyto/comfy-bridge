# Comfy Bridge — Python + uv

## Подключить Mac через Authentik

Запусти ComfyUI. Распакуй архив и открой терминал в папке проекта:

```sh
uv run --locked python -m comfy_bridge worker
```

Откроется браузер с входом в Authentik. Если последний вход с паролем и passkey был не более 60 секунд назад, Authentik использует его и не спрашивает пароль повторно. Затем утилита подключится к `comfy.camerapath.dev`. Когда увидишь `Connected to relay`, оставь терминал и ComfyUI открытыми. SSH и файл токена больше не нужны. Старый worker-токен публичный сервис не принимает. Если ComfyUI запущен на другом порту, укажи `--comfy http://127.0.0.1:PORT`.

Возврат из браузера идёт на `127.0.0.1:8766` только на этом Mac. Если порт занят, останови второй экземпляр worker или другой процесс на этом порту. Каждый токен доступа действует 30 минут. Worker обновляет его сам, пока не пройдёт 12 часов с входа, и кратко переподключается между командами. Токен продления хранится только в памяти. После перезапуска, достижения 12 часов или отказа в продлении требуется новый вход. Уже отправленные задания ComfyUI продолжают считаться при переподключении.

## Быстрая проверка на Mac без VPS

Распакуй архив и открой терминал в распакованной папке. Нужны `uv` и запущенный ComfyUI с API заданий (целевой интерфейс — ComfyUI v0.48.0). Go не нужен. При первом запуске `uv` может скачать Python 3.13 и зависимости; дальше на том же Mac можно добавить `--offline` перед `--locked`.

```sh
uv sync --locked
uv run --locked python -m comfy_bridge smoke
```

`smoke` временно запускает relay на случайном порту `127.0.0.1`, выдаёт случайные токены в памяти, подключает worker, сохраняет редакторский граф, запускает `EmptyImage → SaveImage`, ждёт завершения и скачивает `comfy-bridge-smoke.png` (64×64). Граф останется в **Workflows → Remote** под именем **Проверка Comfy Bridge** с коротким ID, а relay выключится при выходе. Не нужны веса, SSH, домен или подключение к нашему VPS. Если ComfyUI слушает другой порт, передай `--comfy http://127.0.0.1:PORT`. Для повторного запуска укажи новый `--out another.png`: существующие файлы не перезаписываются. Проверка не останавливает другие задания, а новый граф может ожидать своей очереди.

## Локальные relay, worker и ctl по отдельности

Первый терминал на Mac для полностью локальной проверки:

```sh
uv run --locked python -m comfy_bridge init --dir .bridge-test
uv run --locked python -m comfy_bridge relay \
  --operator-token-file .bridge-test/operator.token \
  --worker-token-file .bridge-test/worker.token
```

Во втором терминале подключись к своему *локальному* relay:

```sh
uv run --locked python -m comfy_bridge worker --token-file .bridge-test/worker.token
```

С `--token-file` адрес по умолчанию — локальный `http://127.0.0.1:8765`. Если явно указать локальный адрес `--relay http://127.0.0.1:8765`, но не дать файл, worker запросит токен без отображения. `Ctrl-C` отключает worker, но не отменяет отправленное задание.

Оператор на машине relay, в третьем терминале:

```sh
op=.bridge-test/operator.token
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op ping
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op submit \
  --graph examples/smoke-api.json --editor examples/smoke-editor.json --name "Проверка Comfy Bridge"
# Подставь UUID из строки Job ID:
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id JOB_ID --out result.png
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op cancel --id RUNNING_JOB_ID
```

`watch` показывает последний прогресс сэмплера, если он есть; тест `EmptyImage` слишком прост для наблюдения прогресса и отмены. Отдельно передавай редакторский и API-экспорт одного и того же графа. Worker проверяет запись редакторского файла перед отправкой, а в API-графе заменяет путь `SaveImage` на `remote/JOB_ID/image_NODE`. Принимаются только разрешённые ноды, один выход, локальные имена моделей и встроенные JPEG/PNG. Для теста FLUX используй одну ветку. Выдача ограничена PNG, принадлежащими этому заданию. Отмена адресная, без глобального `/interrupt`.

Для новых графов `ctl --op submit --name` задаёт читаемое имя; без `--name` берётся имя редакторского файла. Worker дописывает короткий ID, например `FLUX 3 — Гидрокостюм — Взгляд в камеру — 028fc3dc.json`. Имя сохраняется вместе с графом и не влияет на запуск, ID или путь к PNG. Старые графы остаются как были. Достаточно обновить worker на Mac и CLI отправителя; работающий relay обновлять не нужно.

## Границы прототипа

- Один доверенный Mac и один оператор. Наружу открыт только `/v1/worker` за WSS. Для оператора по-прежнему отдельный локальный токен; его API и локальный ComfyUI снаружи недоступны. Нет удалённого шелла, установки нод или произвольного чтения файлов.
- Учёт заданий держится в памяти worker и переживает обрыв соединения, но не остановку процесса. Если submit завершился без подтверждения, проверяй тот же UUID, не повторяй отправку вслепую. Ошибка HTTP 409 может означать занятый worker.
- `smoke` проверяет установленный ComfyUI без Authentik. Тесты ниже дополнительно проверяют callback, обмен PKCE, проверку токенов, WebSocket и отключение при истечении срока на тестовых сервисах.

```sh
uv run --locked python -m unittest discover -s tests -v
```
