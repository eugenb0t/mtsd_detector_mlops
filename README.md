# MTSD Detector MLOps

Учебный репозиторий курса MLOps: асинхронный FastAPI-сервис как каркас пайплайна детекции дорожных знаков (Mapillary MTSD → train → gates → artifacts).

Репозиторий: [eugenb0t/mtsd_detector_mlops](https://github.com/eugenb0t/mtsd_detector_mlops)
Образ: `ghcr.io/eugenb0t/mtsd_detector_mlops:<version>`

## Стек

- **uv** — пакетный менеджер + `uv.lock` (воспроизводимая установка)
- **FastAPI** + **uvicorn** + **asyncpg** (runtime / «web»-зависимости в `[project]`)
- **dev**-группа: ruff, pytest, coverage, pre-commit
- **pydantic-settings** + `config.yaml` (env перекрывает YAML: `APP_`, nested `__`)
- **Docker / Compose**, **GitHub Actions** (CI → CD/GHCR)

## Быстрый старт

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cp .env.example .env   # optional local overrides
uv sync
uv run pre-commit install
make cov
make up-db
uv run uvicorn mtsd_detector.app:create_app --factory --host 0.0.0.0 --port 8000
```

Браузер: http://127.0.0.1:8000/ → редирект на Swagger (`/docs`).

Полный прикладной стек: `make up-prod`. Smoke: `make smoke`. Обычный
`docker compose up -d` запускает API, worker и их зависимости; стек наблюдаемости
включается отдельными профилями ДЗ5.

### Эндпоинты

| Метод | Путь | Зачем |
|-------|------|--------|
| GET | `/healthz` | liveness **вне** `/api/v1` (стабильный путь проб, без БД) |
| GET | `/api/v1/version` | версия из package metadata (= `pyproject.toml`) |
| GET | `/api/v1/health` | версии third-party + latency (async Postgres) |

Подробнее и ответы на ловушки защиты: [docs/hw2.md](docs/hw2.md).

## Практическая работа MLflow

Полный контур ДЗ находится в [docs/mlflow-homework.md](docs/mlflow-homework.md):
Compose поднимает отдельный Postgres backend store, файловый artifact store в
отдельном Docker volume и
MLflow Tracking/Registry Server. Detector pipeline использует найденный
подготовленный MTSD20 (`val.jsonl` с bbox-аннотациями), оценивает два внешних
ONNX detector checkpoint’а, логирует mAP/latency/диагностику и регистрирует
выбранный полноценный detector с alias `champion`. Датасет и ONNX-веса остаются
вне git.

```bash
cp .env.example .env
uv sync
docker compose up -d mlflow
uv run mlflow-pipeline \
  --prepared-root /media/eugene/data23/mtsd/prepared_mtsd20 \
  --images-root /media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset/images
uv run mlflow-detector \
  --prepared-root /media/eugene/data23/mtsd/prepared_mtsd20 \
  --images-root /media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset/images
docker compose up --build -d app
```

UI: http://127.0.0.1:5000. После регистрации alias приложение загружает
`models:/mtsd20-detector@champion` один раз при старте. `/process` принимает
base64-encoded RGB image и возвращает классы, scores и bounding boxes. POST
контракт и проверка версии описаны в документации ДЗ.

## ДЗ4: FastStream/RabbitMQ backpressure

Практическая работа по конвейеру задач описана в
[docs/hw4-backpressure.md](docs/hw4-backpressure.md). Архитектура состоит из
FastAPI/batch source → bounded RabbitMQ queue → независимые FastStream workers →
PostgreSQL results. Очередь использует `x-max-length=8` и
`x-overflow=reject-publish`; publisher-confirm NACK автоматически замедляет
batch source. Внешний `POST /api/v1/tasks` при переполнении немедленно отвечает
`503` с `Retry-After` (это load shedding на границе системы), а не ждёт очередь.

```bash
docker compose up --build -d --scale worker=1
APP_RABBIT__URL=amqp://guest:guest@127.0.0.1:5672/ \
APP_DATABASE__URL=postgresql://mtsd:mtsd@127.0.0.1:5433/mtsd \
uv run mtsd-source \
  --image /media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset/images \
  --count 100
APP_RABBIT__URL=amqp://guest:guest@127.0.0.1:5672/ \
APP_DATABASE__URL=postgresql://mtsd:mtsd@127.0.0.1:5433/mtsd \
uv run mtsd-experiment \
  --image /media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset/images \
  --count 100 \
  --output artifacts/hw4/bounded-1-worker.jsonl
docker compose up -d --scale worker=2
```

`prefetch_count=2` явно равен `worker_concurrency=2`; inference вынесен из
event loop, модель загружается один раз по MLflow alias, ручной ACK выполняется
после записи результата, а poison messages после ограниченных retry попадают в
DLQ. Эксперимент пишет в динамике queue depth, queue memory, source rate, RSS,
latency и число завершённых задач. Полный сценарий bounded/unbounded и
интеграционный Testcontainers-тест — в документации ДЗ4. Фактический прогон
зафиксировал: bounded/1 worker — ready queue максимум 8, 40/40 DONE;
bounded/2 workers — 40/40 DONE и средняя latency 4275 ms; unbounded/1 worker —
ready queue максимум 38 сообщений при burst из 40. Подробная таблица и
сценарии SIGTERM, DLQ и HTTP load shedding находятся в документации ДЗ4.
Для воспроизводимого прогона защитных сценариев добавлена команда
`mtsd-protection-demo`; она сохраняет JSON-отчёты и проверяет HTTP-заголовки,
отсутствие строк БД после 503, retry/DLQ и обработку SIGTERM под нагрузкой.

Сопоставимые измерения выполнены на одном изображении и по 40 задач в каждом
режиме:

| Режим | Max ready | Max total | Source RSS | Queue memory peak | Средняя latency | DONE |
|---|---:|---:|---:|---:|---:|---:|
| bounded, 1 worker | 8 | 10 | 52.79 MiB | 198432 B | 5642 ms | 40 |
| bounded, 2 workers | 8 | 12 | 53.12 MiB | 198240 B | 4275 ms | 40 |
| unbounded, 1 worker | 38 | 40 | 52.50 MiB | 143576 B | 14088 ms | 40 |

В динамике при 10 s bounded source подтверждал 1.61 задачи/s с одним worker и
2.48 задачи/s с двумя; ready queue в обоих случаях достигала лимита 8. В
unbounded-прогоне источник передал все 40 задач за первые 5 s (7.62 задачи/s),
ready queue достигла 38 и затем дренировалась: в 15 s осталось 22, а средняя
latency выросла до 8384 ms. RSS producer-а оставался около 53 MiB, поскольку
batch генерируется лениво; временная серия также включает memory узла RabbitMQ.

Память в динамике на отметках 5 / 10 / 15 s:

| Режим | Source RSS, MiB | Queue memory, bytes | Rabbit node delta от baseline, bytes |
|---|---|---|---|
| bounded, 1 worker | 52.16 / 52.41 / 52.79 | 164560 / 164560 / 164560 | 749568 / 2400256 / 3362816 |
| bounded, 2 workers | 52.62 / 52.99 / 53.12 | 90072 / 110568 / 110568 | -143360 / 1130496 / 1974272 |
| unbounded, 1 worker | 52.50 / 52.50 / 52.50 | 55904 / 55904 / 55912 | 2379776 / 2777088 / 2867200 |

Heap RabbitMQ колеблется из-за фоновой активности узла, поэтому в отчёте
показываются измеренные значения и baseline, без предположения о линейной
зависимости памяти от длины очереди.

## ДЗ5: наблюдаемость

Стек ДЗ5 подключается Compose-профилем `observability` и не стартует при
обычном `docker compose up`. Он включает Alloy → Loki для логов, OTLP Collector
→ Tempo для трассировок, Collector → Prometheus для метрик, а Grafana получает
источники, dashboard и alert rules. Prometheus также снимает метрики RabbitMQ
по очередям. Alloy собирает Docker stdout через ограниченный socket-proxy
(`POST=0`). Глобальные метки логов ограничены `service`, `level`, `env`;
`task_id` и trace ID остаются полями JSON для поиска.

Скопируйте `.env.example` в `.env` и задайте `OTEL_SDK_DISABLED=false`, затем
запустите полный стек:

```bash
cp .env.example .env
# Set OTEL_SDK_DISABLED=false in .env
make observability-healthcheck
docker compose --profile observability up --build -d --scale worker=1
docker compose --profile observability ps
```

`make observability-healthcheck` собирает статическую HTTP-пробу для distroless
Tempo и Collector; Alloy проверяется запросом `/-/ready` из своего Bash runtime.
Health checks обращаются к readiness endpoints сервисов, а не проверяют только
наличие процесса.

Grafana доступна на http://127.0.0.1:3001. Учётные данные задаются
`GRAFANA_ADMIN_USER` и `GRAFANA_ADMIN_PASSWORD`. Дашборд `Конвейер MTSD:
противодавление и наблюдаемость` показывает ready/unacked и лимит очереди,
скорость публикации и обработки, throughput каждого worker, p50/p95/p99
inference, API, полной длительности задачи и обработки delivery, память
процессов, 503 и DLQ. Worker delivery duration измеряется от входа в handler
до ACK, повторной публикации или маршрутизации в DLQ; отдельная task completion
age охватывает время от `submitted_at` до финального результата, включая ожидание
publisher confirm, очередь RabbitMQ, inference и запись результата.
Alerts: ready очередь выше 90% лимита не менее минуты и
DLQ не пуста. Retention: Loki и Tempo 72 часа, Prometheus 3 дня/512 MB.

Настоящий набор найден на read-only разделе `/media/eugene/data23`:
`/media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset`.
`manifest.json` называет его `mtsd20_letterbox_640` и фиксирует 41 909
изображений 640×640; каждый экспериментальный batch читает разные файлы из
`images/`. Данные остаются вне git. Источник принимает путь к отдельному файлу
для повторяемой нагрузки или к каталогу для потокового чтения набора. Пакетный
прогон через Compose настраивается так:

```bash
MTSD_DATA_ROOT=/media/eugene/data23/mtsd/runs/parallel_b0_b1/kaggle_stage/dataset \
SOURCE_IMAGE=/mnt/mtsd/images \
SOURCE_COUNT=100 \
OTEL_SDK_DISABLED=false \
docker compose --profile batch run --rm source
```

Источник читает и кодирует только текущее изображение, ждёт publisher confirm,
а после NACK повторяет ту же задачу с задержкой; в памяти не накапливается пакет.
API при отказе публикации удаляет reservation `PUBLISHING` и сразу отвечает 503
с `Retry-After`. RabbitMQ middleware переносит trace context, а HTTP,
backpressure wait, inference, DB write и task ID связаны в trace.

Сравнение выполнено 06.11.2026 на одном и том же наборе реальных MTSD20 RGB
изображений, с inference delay 0.25 s, очередью bounded limit 8 и prefetch 2.
Для bounded режимов отправлено по 30 уникальных изображений, для unbounded —
50. Длительность source-публикации измерена от первого scrape до подтверждения
последней задачи; worker throughput — по интервалу от первой до последней
фиксации результата. Эти конечные batch averages включают заполнение начального
буфера: после заполнения bounded-очереди JSONL показывает NACK и ожидание
источника, а добавление второго worker повышает измеренные source и worker rates.
Значения p95 рассчитаны по `completed_at - created_at` в PostgreSQL. RSS воркеров
снят из `process_memory_bytes` в Prometheus с шагом 5 s; RSS источника — из
ограниченного 512 MiB контейнера. Глубина и память очереди снимались через
Management API каждые 250 ms.

| Режим | Workers | Ready max / unacked max / limit | Source tasks/s | Worker tasks/s | Worker RSS max | Source RSS max | DB completion p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bounded, 30 MTSD images | 1 | 8 / 2 / 8 | 2.59 | 1.87 | 705.7 MiB | 61.4 MiB | 5.777 s |
| bounded, 30 MTSD images | 2 | 6 / 4 / 8 | 3.99 | 3.44 | 705.1 / 737.9 MiB | 61.2 MiB | 4.309 s |
| unbounded, 50 MTSD images | 1 | 42 / 2 / none | 88.03 | 1.79 | 748.6 MiB | 61.1 MiB | 27.778 s |

Во всех трёх прогонах 100% задач записаны как DONE. При двух workers
пропускная способность выросла примерно в 1.8 раза, а p95 completion time
снизился на 25%; unbounded burst опубликовал 50 задач примерно за 0.57 s,
после чего ready queue достигла 42 при воркере около 1.8 tasks/s. Максимум RSS
источника остался около 61 MiB для всех batch sizes и не рос вместе с числом
задач. Динамические измерения сохранены в [JSONL bounded/1 worker](artifacts/hw5/real-bounded-1-worker.jsonl), [JSONL bounded/2 workers](artifacts/hw5/real-bounded-2-workers.jsonl), [JSONL unbounded](artifacts/hw5/real-unbounded-1-worker.jsonl) и [Prometheus worker memory series](artifacts/hw5/worker-memory-prometheus.json).

Для проверки именно установившегося режима выполнен дополнительный прогон на
120 новых MTSD-изображениях на одном worker и 300 на двух при очереди с лимитом
8. В устойчивое окно включены интервалы с ready depth не ниже 75% лимита и
положительным числом завершений, пока источник ещё публикует; завершающий drain
после публикации всего batch не включён. Source rate считается по разности
счётчиков подтверждённых публикаций между началом и концом окна, worker rate —
по разности числа новых уникальных DONE в БД за тот же интервал. p95 вычислен из
`completed_at - created_at`; отдельный latency JSONL сохраняет каждое сырое
значение для независимой проверки.

| Режим | DONE | Окно: интервалы / секунды | Source tasks/s | Worker tasks/s | Completion p95 |
|---|---:|---:|---:|---:|---:|
| bounded, 1 worker | 120/120 | 48 / 47.8 | 1.968 | 1.968 | 5.241 s |
| bounded, 2 workers | 300/300 | 28 / 76.6 | 3.421 | 3.408 | 3.821 s |

Разница source/worker rate в установившихся окнах — менее 0.1% на одном worker
и 0.4% на двух. Добавление второго worker повысило измеренный worker throughput
на 73% и снизило p95 на 27%. Сырые динамические
серии и latency:
[1 worker](artifacts/hw5/real-bounded-steady-1-worker.jsonl),
[1 worker latency](artifacts/hw5/real-bounded-steady-1-worker.latency.jsonl),
[2 workers](artifacts/hw5/real-bounded-steady-2-workers-long.jsonl),
[2 workers latency](artifacts/hw5/real-bounded-steady-2-workers-long.latency.jsonl).

Отдельно проверен перегрузочный alert: воркер штатно остановлен при пустой
очереди, источник довёл ready depth до 8 и ждал publisher confirm retry; Grafana
перевела `Task queue above 90% capacity` в `active` после `for: 1m`. После
повторного старта worker весь batch завершился, 30/30 DONE, без потери задач.
Этот прогон и его ряды — [JSONL queue alert](artifacts/hw5/real-queue-alert.jsonl).
Снимок firing-состояния queue alert и RabbitMQ counters сохранён в
[queue-alert-fired.json](artifacts/hw5/queue-alert-fired.json). Заведомо
некорректное сообщение отправлено в DLQ; `Dead-letter queue contains messages`
также реально перешёл в `firing`, событие и trace зафиксированы в
[dlq-alert-fired.json](artifacts/hw5/dlq-alert-fired.json). После снимка
подтверждено удалено только это сообщение с тестовым `task_id`; DLQ снова пуста.
При заполненной очереди source trace содержит 23 span-а ожидания
`source.backpressure.wait` и отказ publisher confirm; доказательство сохранено
в [backpressure-trace-proof.json](artifacts/hw5/backpressure-trace-proof.json).
Для trace-корреляции реальный `POST /api/v1/tasks` завершён как DONE; поиск по
`task_id` в Loki вернул три связанные записи, а Tempo trace содержит 15 spans
от HTTP submit до inference и записи БД: [trace proof](artifacts/hw5/trace-proof.json).
Правило DLQ provisioned; сообщения в DLQ намеренно не оставлялись после
проверок, чтобы не менять постоянные данные RabbitMQ.

## ДЗ6: агент для MTSD-конвейера

`POST /api/v1/agent/chat` добавляет к MTSD-пайплайну operations-агента на
`bonsai2-27b` через OpenAI-совместимый учебный шлюз. Он отвечает на вопросы о
состоянии конвейера, запрашивая текущую глубину RabbitMQ через Management API,
последние события API/worker из Loki и статус конкретной задачи из PostgreSQL.
Ответы об operational state должны быть подтверждены результатами инструментов;
содержимое логов трактуется как недоверенные данные. Текст запросов и изображения
не записываются в логи приложения.

Для локального запуска положите выданный вам ключ в игнорируемый Git файл `.env`
как `FTII_LLM_API_KEY=...`. Не вставляйте ключ в командную строку, YAML, исходники
или README. Compose передаст его только API контейнеру. Поднимите API и сервисы
наблюдаемости, нужные read-инструментам:

```bash
docker compose --profile observability up --build -d --scale worker=1
curl -s http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Проверь очередь и найди последние ошибки worker за 10 минут"}'
```

Если ключ не настроен, endpoint возвращает `503`; если исчерпан локальный лимит
20 запросов в минуту, возвращается `429` с `Retry-After`. Параллельность запросов
ограничена двумя, как требует лимит шлюза. Тело запроса допускает JPEG, PNG и WebP
до 4 MB. Для визуального вопроса добавьте поле `image_base64` с base64 файла;
изображение передаётся модели как multimodal input. Например, файл можно
закодировать локально и сформировать JSON в клиенте, не отправляя его в shell
аргументах вместе с ключом.

Защитный сценарий действия: приложите RGB MTSD-изображение и отправьте явный
запрос на inference с `allow_actions: true`. Только тогда агенту доступен tool
`submit_for_detection`; он использует существующий `TaskSource` и RabbitMQ, а в
ответе возвращает принятый `task_id` и `status_url`. Без картинки или явного
разрешения tool отсутствует. Переполненная очередь отклоняет публикацию, задача
не остаётся принятой. После получения ID проверьте результат обычным endpoint:

```bash
curl -s http://127.0.0.1:8000/api/v1/tasks/TASK_ID
```

Мультимодальность соответствует домену: дорожные знаки и bounding boxes находятся
на RGB-изображениях MTSD. Агент может описать присланную картинку или выполнить
явно разрешённую передачу в существующий детектор; эти режимы различаются, и
визуальный ответ LLM не выдаётся за MLflow inference. Для демонстрации используйте
публичные учебные изображения: шлюз хранит запросы и ответы в своих логах до 30
дней.

В проекте используется один агент. Его область — единый сценарий «прочитать
метрики/логи/статус, затем при явном согласии инициировать одну задачу». Несколько
специализированных агентов здесь дублировали бы один и тот же контекст и доступ к
системе, добавили бы сетевые вызовы, задержку и риск конкурирующих повторных
действий. Разделение на отдельных агентов не даёт независимой экспертизы, поэтому
мультиагентность для этого проекта избыточна.

| Проверяемое требование | Демонстрация |
|---|---|
| Вопрос к агенту о состоянии системы | `POST /api/v1/agent/chat`; показать в ответе вызовы RabbitMQ/Loki tools |
| Инструментальное действие | приложить MTSD RGB image, запросить inference и разрешить `allow_actions`; затем опросить `status_url` |
| Управление нагрузкой и ошибка | выключить Loki или заполнить очередь: агент сообщает недоступность инструмента/отказ публикации, не выдумывая состояние |
| Работа с изображением | приложить учебное RGB изображение и спросить о знаках; отдельно проверить submission в MLflow pipeline |
| Обоснование архитектуры | объяснить единую область ответственности и цену координации нескольких агентов |
| Защита ключа и лимитов | показать конфигурацию без значения ключа; две параллельные сессии и ограничение частоты |

Агент публикует `agent_requests`, `agent_tool_calls` и
`agent_request_duration_seconds` через настроенный OpenTelemetry exporter. Код
агента покрыт unit-тестами с подменённым OpenAI-клиентом; live-демо шлюза требует
локально настроенного ключа и работающего Compose-профиля наблюдаемости.

## Конфигурация

- YAML: `config.yaml`
- Env example: [.env.example](.env.example) → `.env` (не в git)
- Compose подхватывает `${POSTGRES_*}` / `APP_DATABASE__URL`

Внутри compose-сети DSN: `postgresql://…@postgres:5432/…` (DNS-имя сервиса, порт контейнера). С хоста для `uv run`: `…@127.0.0.1:5433/…`.

## CI / CD

| Workflow | Триггер | Действие |
|----------|---------|----------|
| CI | push/PR `main`, теги `v*`, reusable | ruff lint + format `--check`, `uv lock --check`, pytest + coverage ≥80% |
| CD | тег `v*` или `workflow_dispatch` | **сначала CI**, затем build/push GHCR |

**Почему CD на тегах:** не плодим образы на каждый коммит; semver тега = `pyproject.toml` = `/api/v1/version`.

```bash
# после bump version в pyproject.toml
git tag v0.1.2 && git push origin v0.1.2
```

Теги образа: `:0.1.2`, `:sha-<short>`, `:latest`.
Пакет GHCR должен быть **Public** (Settings пакета), иначе anonymous `docker pull` даст 401.

## Структура

```text
src/mtsd_detector/   # async FastAPI (api / services / schemas)
config.yaml
.env.example
tests/
Dockerfile
docker-compose.yml
.github/workflows/
architecture/
docs/
```

## Лицензия

MIT — [LICENSE](LICENSE).
