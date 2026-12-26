# Comfy Bridge — Python + uv

## Установка и обновление через Git

На машине с ComfyUI клонируй репозиторий один раз:

```sh
git clone https://github.com/vinneyto/comfy-bridge.git
cd comfy-bridge
uv sync --locked
```

Для обновления останови воркер, в этой же папке выполни `git pull --ff-only` и запусти воркер заново. `uv run --locked` подхватит обновлённые зависимости. Веса и пользовательские данные ComfyUI не хранятся в репозитории и при обновлении не меняются.

## Подключить Mac через Authentik

Для ComfyUI Local с папками `~/ComfyUI-local/models` и `~/ComfyUI-local/custom_nodes` запусти из клона:

```sh
uv run --locked ./scripts/mac-worker
```

Скрипт запускает воркер через `caffeinate` с VACE, API-графами, загрузкой закреплённых моделей и установкой одобренных нод. Он создаёт `~/.config/comfy-bridge/packages.json`, только если его ещё нет; существующий каталог не перезаписывается. Каталог перечитывается без перезапуска воркера. Скрипт не выполняет `git pull` и не устанавливает пакеты сам.

### Ручной запуск

Запусти ComfyUI и открой терминал в папке проекта:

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
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op capabilities
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op submit \
  --graph examples/smoke-api.json --editor examples/smoke-editor.json --name "Проверка Comfy Bridge"
# Подставь UUID из строки Job ID:
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id JOB_ID --out result.png
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op cancel --id RUNNING_JOB_ID
```

`capabilities` требует обновлённых relay и worker. Это снимок активного ComfyUI по запросу: версия, память, бэкенд, зарегистрированные ноды, возможные ноды видео/аудио/3D/CV, партнёрские API-ноды и имена моделей из поддерживаемых папок. Команда не запускает графы и не отдаёт пути, аргументы запуска, настройки нод, имена устройств или учётные данные. `unavailable` перечисляет неудачные чтения, `truncated_model_folders` и `nodes.truncated` показывают, где список ограничен. Наличие нод и весов не гарантирует, что конкретный граф заработает. Отдельно показан список нод и форматов, разрешённых для удалённого запуска: обнаружение видеонод не разрешает запуск видео через мост.

Тот же снимок можно снять прямо на Mac без relay, токена и перезапуска ComfyUI:

```sh
uv run --locked python -m comfy_bridge inspect > comfy-capabilities.json
```

`watch` показывает последний прогресс сэмплера, если он есть; тест `EmptyImage` слишком прост для наблюдения прогресса и отмены. Отдельно передавай редакторский и API-экспорт одного и того же графа. Worker проверяет запись редакторского файла перед отправкой, а в API-графе заменяет путь `SaveImage` на `remote/JOB_ID/image_NODE`. Принимаются только разрешённые ноды, один выход, локальные имена моделей и встроенные JPEG/PNG. Для теста FLUX используй одну ветку. Выдача ограничена PNG, принадлежащими этому заданию. Отмена адресная, без глобального `/interrupt`.

Для новых графов `ctl --op submit --name` задаёт читаемое имя; без `--name` берётся имя редакторского файла. Worker дописывает короткий ID, например `FLUX 3 — Гидрокостюм — Взгляд в камеру — 028fc3dc.json`. Имя сохраняется вместе с графом и не влияет на запуск, ID или путь к PNG. Старые графы остаются как были. Достаточно обновить worker на Mac и CLI отправителя; работающий relay обновлять не нужно.

## Скачивание весов и установка нод через мост

Нужны новые relay и worker. Разрешение выключено по умолчанию. На Mac владелец один раз выбирает каталоги, которые использует запущенный ComfyUI, и запускает worker с локальным списком одобренных пакетов:

```sh
uv run --locked python -m comfy_bridge worker \
  --dependency-catalog examples/wan-vace-dependencies.json \
  --models-dir '/абсолютный/путь/к/папке/models'
```

В примере разрешены только четыре веса VACE (~16 GB). Не угадывай путь к `models`: у ComfyUI Desktop это может быть отдельная папка. Если в локальном списке есть пакеты `kind: node`, передай также `--custom-nodes-dir '/абсолютный/путь/к/custom_nodes'`. Не выдавай эти права другому системному пользователю и не клади каталог в общую папку. Для нового пакета владелец сначала локально одобряет точную версию, размер и SHA256. По умолчанию worker читает список при запуске; для обновления без перезапуска есть отдельный opt-in ниже. Пустой worker без этих флагов по-прежнему умеет запускать разрешённые фото-графы, но не может устанавливать зависимости.

На стороне оператора:

```sh
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-list
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-install --package wan-vace-vae
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-status --id JOB_ID
```

По сети к worker уходит только ID пакета, не URL, путь или команда. Mac сам скачивает байты, проверяет размер и SHA256, затем помещает файл без перезаписи существующего. Один перенос за раз. При потере ответа запроси статус по тому же UUID. Запись об установке живёт в памяти worker; после перезапуска проверь каталог и файлы, не считай `unknown` доказательством отсутствия установки. `present` означает, что существующий файл полностью совпал. `restart_required` для нод означает запись файлов, а не успешную загрузку плагина в ComfyUI.

Не перемещай выбранные папки во время скачивания. При обычной остановке worker убирает незавершённые файлы. После аварийного завершения может остаться скрытая папка `.comfy-bridge-<32 шестнадцатеричных символа>.disabled` с `payload.partial` и, для нод, `staged`. Если нужно освободить место, сначала убедись, что worker остановлен и других установок нет, затем проверь содержимое и убери только конкретную оставшуюся папку внутри выбранной категории моделей или `custom_nodes`. Не удаляй готовый `.safetensors` или папку ноды. Повторный запуск ошибочной загрузки требует нового UUID и начинает скачивание заново.

Для весов локальная запись содержит `kind`, `folder`, `name`, `url`, `size`, `sha256`; принимаются только `.safetensors` с закреплённой ревизией Hugging Face. Для пакета нод запись устроена так (токены в угловых скобках — нерабочие шаблоны, замени их после проверки выбранного репозитория и архива):

```json
{
  "approved-node-id": {
    "kind": "node",
    "name": "reviewed-node-directory",
    "url": "https://codeload.github.com/OWNER/REPOSITORY/zip/<40-hex-commit>",
    "size": 1,
    "sha256": "<64-hex-SHA256-of-the-exact-zip>"
  }
}
```

Ноды — исполняемый код после загрузки в ComfyUI. Разрешай только проверенные ZIP конкретного коммита, которым не нужны сторонние Python-зависимости или установочные скрипты. Мост не запускает `pip`, shell и установочные хуки, не перезапускает ComfyUI. После установки нод нужен перезапуск ComfyUI и проверка регистрации нод через `capabilities`. Пакеты с отдельными зависимостями этой версией не поддерживаются.

Скачивание зависимостей не меняет список разрешённых нод для удалённой генерации.

### Установить Wan VACE 14B через мост

Каталог `examples/wan-vace-14b-dependencies.json` разрешает скачать только официальный FP16-файл Comfy-Org (34,68 GB). Проверь, что на диске с папкой моделей есть хотя бы 35 GB свободного места для установки; для рендера оставь дополнительный запас. Уже установленные Wan VAE и UMT5 скачивать повторно не нужно.

На Mac из свежего checkout:

```sh
caffeinate -i uv run --locked python -m comfy_bridge worker --enable-vace \
  --dependency-catalog examples/wan-vace-14b-dependencies.json \
  --models-dir "$HOME/ComfyUI-local/models"
```

Это только разрешает установку. Когда воркер подключится, оператор запускает `ctl --op deps-install --package wan-vace-14b` с локальным токеном оператора. Каталог не меняет фиксированный профиль `vace-submit`. Для теста 720p с маской см. отдельный opt-in `workflow-submit` ниже.

Для FP8 используй `examples/wan-vace-14b-fp8-dependencies.json` и ID `wan-vace-14b-fp8` вместо FP16. Это отдельная community-сборка размером 17,34 GB.

На стороне оператора `ctl --op deps-status --id JOB_ID` показывает число записанных байтов (`progress.value`) и размер пакета (`progress.max`). Чтобы следить за загрузкой без ручных запросов:

```sh
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-watch --id JOB_ID
```

Наблюдатель каждые пять секунд сообщает фазу, процент и, когда байты растут между замерами, скорость и примерный остаток времени скачивания. `100%` в фазе `verifying` ещё не означает, что файл установлен: дождись `state: completed`. `Ctrl+C` в наблюдателе останавливает только наблюдение, не скачивание. Старые воркеры возвращают статус без счётчика; протокол relay не меняется.

## Короткое видео Wan VACE через мост

В 0.7.0 обновляются relay и воркер. На Mac из папки нового релиза при запущенном ComfyUI:

```sh
caffeinate -i uv run --locked python -m comfy_bridge worker --enable-vace
```

Каталог моделей не обязателен для рендера: уже установленные веса используются автоматически. Чтобы сохранить возможность устанавливать веса, добавь прежние `--dependency-catalog` и `--models-dir`. `capabilities.bridge.video_profiles` должен содержать `wan-vace-1.3b-short`; на старом воркере или без opt-in видеозапуск отклоняется.

У оператора:

```sh
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op vace-submit \
  --clip rave-control.mp4 --reference rave-reference.jpg --prompt 'Change the dress; preserve people and movement.'
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id JOB_ID --out result.mp4
```

Профиль принимает **немой H.264 MP4, 768×432, 33 кадра, 16 fps** (до 4 MiB), JPEG 768×432 (до 1 MiB) и текст. Он не принимает произвольный видеограф, модели, пути, URL или параметры кодера. Для нового исходника сначала подготовь такой клип. Воркер проверяет декодированные кадры, нормализует MP4 встроенным FFmpeg, помещает входы в `ComfyUI/input` под именами с UUID, сверяет байты, сохраняет редакторский граф в `Workflows → Remote` и отправляет его в локальный ComfyUI. Один активный видеоджоб на процесс воркера. После завершения выдаётся только декодируемый MP4 (до 12 MiB) из выхода `SaveVideo` этого UUID; MP4-метаданные ComfyUI удаляются из выдачи. Граф и медиа остаются на Mac. Следи за статусом по прежнему UUID при потере ответа; не запускай повтор вслепую. Поддержка PNG и установок сохраняется. Первый `uv run --locked` скачает пакет со встроенным FFmpeg, если его нет в кэше; отдельная установка FFmpeg на Mac не нужна.

## Opt-in: декларативные API-графы

Нужны обновлённые relay, CLI и worker, а на стороне worker — **ComfyUI v0.48.0** на loopback. Установленные веса и совместимое устройство всё ещё обязательны для инференса. На стороне владельца:

```sh
uv run --locked python -m comfy_bridge worker --enable-workflow-submit
# Для отдельного локального теста добавь --token-file .bridge-test/worker.token.
```

`ctl --op capabilities` показывает `capabilities.bridge.workflow_submit.enabled`, статический список `reviewed_nodes` и пределы. Это не гарантия регистрации или работоспособности модели: перед записью входов worker заново проверяет версию, точное имя и `python_module` каждого класса через локальный `/object_info`. Отсутствующий класс, сторонняя подмена или неизвестный класс — отказ. Опция доверяет локальному ComfyUI и не защищает от уже скомпрометированного локального Python-процесса. Старый worker или worker без opt-in не получает новую команду от relay. `submit` и `vace-submit` остаются отдельными командами.

На стороне оператора (`$op` — путь к существующему токену; `--relay` при необходимости):

```sh
# Короткая проверка PNG без весов:
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op workflow-submit \
  --graph examples/smoke-api.json
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id PNG_JOB_ID --out result.png

# Кандидат Wan VACE 14B FP8: 1280×720, 33 кадра, контрольный клип и маска.
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op workflow-submit \
  --graph examples/workflow-wan-vace-720p-api.json \
  --media control:mp4=control.mp4 --media mask:mp4=mask.mp4 --media reference:png=reference.png
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id VIDEO_JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id VIDEO_JOB_ID --out result.mp4
```

- `--graph` — API-экспорт, без внешней обёртки `prompt`. Не принимаются браузерные метаданные или редакторский JSON: для этой команды ничего не сохраняется в **Workflows → Remote**. API-поля, ссылки и значения сверяются со статической схемой; подписи `_meta.title` не передаются. Только один `SaveImage` или `SaveVideo`. URI, подгружаемые текстовые embeddings, пути, произвольные ноды/API-вызовы и произвольная настройка кодека не поддерживаются; имена моделей — только локальные basename `.safetensors`.
- `--media ALIAS:FORMAT=FILE` читает файл **на стороне оператора**; worker получает только алиас, тип `png`, `jpeg` или `mp4` и встроенные байты. Граф ссылается на алиасы в `LoadImage.image`/`LoadVideo.file`. До четырёх входов, включая не более двух MP4; лимиты 2 MiB на PNG/JPEG, 4 MiB на MP4 и 7 MiB суммарно до и после нормализации. PNG/JPEG — ровно один кадр, не более 2048 по каждой стороне и 2 Mi пикселей. MP4 — обычный немой H.264 с одним треком, без внешних ссылок, чётные размеры в пределах 1280×720 (или 720×1280), 1–33 кадра, целые 1–30 fps. Worker декодирует, нормализует и проверяет входы, затем загружает их под именами с UUID и сверяет запись. Для примера VACE подготовь контроль и маску из одних и тех же 33 кадров при 16 fps; `ImageToMask` использует красный канал маски (у ч/б все каналы одинаковы).
- Выдаётся только один PNG или MP4 (до 12 MiB) из точного узла сохранения и подпапки `remote/UUID`. Worker проверяет размеры/кадры/fps по плану и нормализует выдаваемые байты. На диске ComfyUI остаются загруженные входы и результаты, в том числе возможны частично загруженные входы при ошибке; автоматического удаления нет. Одновременно допускается одно активное декларативное задание, а видео делит ограничение с `vace-submit`. Не отправляй задание повторно после неоднозначного ответа: проверь прежний UUID с `status`.
- Пример VACE проверен с настоящими медиа через CLI → relay → worker → тестовый ComfyUI; это не подтверждение 14B-инференса, качества, памяти или скорости на Mac. Фактический результат, не совпадающий с вычисленными параметрами графа, не выдаётся.

## Opt-in: обновляемый локальный каталог и дескриптор модели

Флаги совместимы между собой и с `--enable-workflow-submit`, но независимы. Владелец worker выбирает каталоги установки **локально**:

```sh
uv run --locked python -m comfy_bridge worker \
  --reload-dependency-catalog --dependency-catalog "$HOME/bridge-packages.json" \
  --allow-runtime-models --models-dir "$HOME/ComfyUI-local/models"
```

- С `--reload-dependency-catalog` владелец заменяет локальный JSON атомарно (новый файл, затем rename на прежнее имя); `{}` — пустой каталог. Список и разрешение **новых** установок читают текущий файл. Неисправный каталог блокирует новые установки, уже начатая использует ранее одобренный неизменяемый пакет и его размер. `deps-install --package ID` не меняется: ZIP с нодами по-прежнему возможен только через локально одобренный каталог и явный `--custom-nodes-dir`.
- С `--allow-runtime-models` и явным `--models-dir` (каталог JSON необязателен) оператор может передать **одну запись** вида `kind`, `folder`, `name`, `url`, `size`, `sha256` без внешнего ключа пакета. Используется тот же строгий разбор закреплённой ревизии Hugging Face и `.safetensors`. Нет удалённого выбора корневого пути, установки нод по дескриптору, `pip`, shell или автоматического перезапуска. Включай этот режим только для доверенного оператора. Даже допустимый дескриптор может потребовать значительное место на диске/трафик; проверь их до запуска. При отключённой опции или старом worker relay не отправит команду.

Для `deps-install-model` worker проверяет размер и SHA-256, а затем — структуру Safetensors до публикации файла или возврата `present`. Проверка читает заголовок (до 8 МиБ), не загружая тензоры: типы с целым числом байт на элемент поддерживаются, включая `F8_E4M3` для Wan FP8; упакованные типы меньше байта не поддерживаются. Загрузка по ID из доверенного локального каталога по-прежнему проверяет размер и SHA-256 без новой проверки формата.

```sh
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-install-model \
  --model-descriptor pinned-model.json
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-watch --id INSTALL_JOB_ID
```

`capabilities.bridge.dependency_catalog_reload` и `capabilities.bridge.runtime_model_install` отражают opt-in. Как и для локального каталога, receipt привязан к UUID установки, а не к имени файла. Новый UUID нужен для другой установки; завершение не означает, что ComfyUI зарегистрировал или успешно использовал модель.

## 3D из одной фотографии через мост

Обнови relay и CLI на операторской стороне. После завершения активных загрузок останови только worker, обнови его checkout и запусти из клона:

```sh
git pull --ff-only origin main
uv run --locked ./scripts/mac-worker --enable-geometry
```

В ручном запуске нужны оба флага: `--enable-workflow-submit --enable-geometry`. Графы рассчитаны на ComfyUI **0.48.0**. Обновлять или перезапускать сам ComfyUI не требуется для изменения протокола моста. `capabilities.bridge.geometry_workflows` показывает opt-in и лимит результата; наличие нод, весов и успешный рендер проверяются отдельно.

На стороне оператора (`op` — путь к локальному токену оператора):

```sh
# Меш Hunyuan3D v2.1, без текстуры
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op workflow-submit \
  --graph examples/workflow-hunyuan3d-api.json --media photo:jpeg=portrait.jpg
# Подставь UUID из строки Job ID:
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op watch --id JOB_ID
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op asset --id JOB_ID --out portrait.glb
```

Для Gaussian splat используй `examples/workflow-triposplat-api.json` и выход `portrait.spz`. Граф использует `triposplat_fp16.safetensors`, `triposplat_vae_decoder_fp16.safetensors`, `dino_v3_vit_h.safetensors`, `flux2-vae.safetensors` и BiRefNet для удаления фона. Если BiRefNet отсутствует, при включённом `--allow-runtime-models` его можно установить из закреплённого дескриптора:

```sh
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-install-model \
  --model-descriptor examples/birefnet-model.json
uv run --locked python -m comfy_bridge ctl --token-file "$op" --op deps-watch --id INSTALL_JOB_ID
```

Разрешены только два проверенных графа, один JPEG/PNG на входе и один файл на выходе. После завершения worker читает файл только по результату проверенного `SaveGLB` в `output/remote/<UUID>/`, валидирует содержимое и возвращает его через существующий `asset`. Лимит — 12 МиБ, relay не открывает новые маршруты. CLI не перезаписывает существующий файл. Из одной фотографии невидимые ракурсы достраиваются моделью.

## Границы прототипа

- Один доверенный Mac и один оператор. Наружу открыт только `/v1/worker` за WSS. Для оператора по-прежнему отдельный локальный токен; его API и локальный ComfyUI снаружи недоступны. Нет удалённого шелла и произвольного чтения файлов. Установка ограничена локально разрешёнными каталогами установки, закреплёнными моделями и, для кода, локально одобренным каталогом.
- Учёт заданий держится в памяти worker и переживает обрыв соединения, но не остановку процесса. Если submit завершился без подтверждения, проверяй тот же UUID, не повторяй отправку вслепую. Ошибка HTTP 409 может означать занятый worker.
- `smoke` проверяет установленный ComfyUI без Authentik. Тесты ниже дополнительно проверяют callback, обмен PKCE, проверку токенов, WebSocket и отключение при истечении срока на тестовых сервисах.

```sh
uv run --locked python -m unittest discover -s tests -v
```
