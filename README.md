# Comfy Bridge — Python + uv

## Быстрая проверка на Mac без VPS

Распакуй архив и открой терминал в распакованной папке. Нужны `uv` и запущенный ComfyUI с API заданий (целевой интерфейс — ComfyUI v0.48.0). Go не нужен. При первом запуске `uv` может скачать Python 3.13 и зависимости; дальше на том же Mac можно добавить `--offline` перед `--locked`.

```sh
uv sync --locked
uv run --locked python -m comfy_bridge smoke
```

`smoke` временно запускает relay на случайном порту `127.0.0.1`, выдаёт случайные токены в памяти, подключает worker, сохраняет редакторский граф, запускает `EmptyImage → SaveImage`, ждёт завершения и скачивает `comfy-bridge-smoke.png` (64×64). Граф останется в **Workflows → Remote → JOB_ID.json**, а relay выключится при выходе. Не нужны веса, SSH, домен или подключение к нашему VPS. Если ComfyUI слушает другой порт, передай `--comfy http://127.0.0.1:PORT`. Для повторного запуска укажи новый `--out another.png`: существующие файлы не перезаписываются. Проверка не останавливает другие задания, а новый граф может ожидать своей очереди.

## Relay, worker и ctl по отдельности

Терминал сервера, либо первый терминал на Mac для полностью локальной проверки:

```sh
uv run --locked python -m comfy_bridge init --dir .bridge-test
uv run --locked python -m comfy_bridge relay \
  --operator-token-file .bridge-test/operator.token \
  --worker-token-file .bridge-test/worker.token
```

Для приватной проверки с VPS оставь relay на `127.0.0.1:8765` и открой с Mac существующий SSH-доступ (замени `SSH_HOST` на свой настроенный сервер):

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 deploy@SSH_HOST
```

На Mac во втором терминале (передай *только* файл worker-токена через доверенный приватный канал, например SSH; не отправляй токены в чат):

```sh
uv run --locked python -m comfy_bridge worker --token-file .bridge-test/worker.token
```

Без `--token-file` worker запросит токен в терминале без отображения. Аргументы по умолчанию: relay на `http://127.0.0.1:8765`, ComfyUI на `http://127.0.0.1:8188`. `Ctrl-C` отключает worker, но не отменяет отправленное задание.

Оператор на машине relay, в третьем терминале:

```sh
op=.bridge-test/operator.token
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op ping
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op submit \
  --graph examples/smoke-api.json --editor examples/smoke-editor.json
# Подставь UUID из строки Job ID:
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id JOB_ID --out result.png
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op cancel --id RUNNING_JOB_ID
```

`watch` показывает последний прогресс сэмплера, если он есть; тест `EmptyImage` слишком прост для наблюдения прогресса и отмены. Отдельно передавай редакторский и API-экспорт одного и того же графа. Worker проверяет запись редакторского файла перед отправкой, а в API-графе заменяет путь `SaveImage` на `remote/JOB_ID/image_NODE`. Принимаются только разрешённые ноды, один выход, локальные имена моделей и встроенные JPEG/PNG. Для теста FLUX используй одну ветку. Выдача ограничена PNG, принадлежащими этому заданию. Отмена адресная, без глобального `/interrupt`.

## Границы прототипа

- Один доверенный Mac и один оператор; разные токены. Нет удалённого шелла, установки нод, произвольных файлов и публичного сервиса. Не выставляй relay/ComfyUI напрямую наружу. При отдельном согласованном размещении — только `/v1/worker` за WSS, операторский API остаётся приватным.
- Учёт заданий держится в памяти worker и переживает обрыв соединения, но не остановку процесса. Если submit завершился без подтверждения, проверяй тот же UUID, не повторяй отправку вслепую. Ошибка HTTP 409 может означать занятый worker.
- Версию для Python проверяли на Linux по HTTP/WebSocket с тестовым ComfyUI API; точная совместимость с установленным ComfyUI на твоём Mac проверяется `smoke`.

```sh
uv run --locked python -m unittest discover -s tests -v
```
