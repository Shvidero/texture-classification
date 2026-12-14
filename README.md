# Классификация текстур материалов по изображениям — EfficientNet-B0

Курсовой проект по компьютерному зрению. Многоклассовая классификация 47 визуальных текстур из [Describable Textures Dataset (DTD)](https://www.robots.ox.ac.uk/~vgg/data/dtd/). Используется одна предобученная EfficientNet-B0 RA4 с замороженной свёрточной частью и обученным линейным классификатором. Для одного предсказания объединяются логиты пяти размеров входа (девять прямых проходов).

| Выборка | Верных ответов | Accuracy | Macro F1 | Loss |
|---|---:|---:|---:|---:|
| Validation | 436 / 564 | 0.7730 | 0.7699 | 0.8974 |
| Test | 1435 / 1880 | **0.7633** | **0.7610** | 0.8587 |

Метрики относятся к зафиксированному запуску `texture`. См. [отчёт](REPORT.md), [подробности эксперимента](DTD_RA4_result.md), [ClearML](CLEARML.md) и сохранённые [результаты теста](checks/test_texture/test.json).

## Требования и данные

Docker с Docker Compose, Linux-контейнеры. Для обучения и проверки на GPU — NVIDIA-драйвер и поддержка CUDA в Docker (проект использует PyTorch 2.6.0 / CUDA 12.4). Микросервис работает на CPU, GPU не обязателен. На Windows подходит Docker Desktop с WSL 2. Для готового API установка Python на хосте и скачивание DTD не требуются.

Исходный DTD содержит 5640 изображений (47 классов по 120). Для первого официального разбиения исключены 9 точных межвыборочных копий, затем 1310 изображений перенесены из Val в Train. Состав зафиксирован в `split.json`: 3187 / 564 / 1880. Удаление выполнялось на уровне списков, а не файлов. Повторы внутри одной части сохранены. Изображения не входят в репозиторий.

Если датасет уже есть, переменная `DTD_DATA` должна указывать на папку, внутри которой находится `dtd/dtd/images`. Например, в PowerShell:

```powershell
$env:DTD_DATA = 'E:/Vibe_Codding/texture-classification/data'
```

На новом компьютере из корня проекта можно скачать DTD стандартным загрузчиком torchvision внутри контейнера (временное подключение `data/` на запись):

```powershell
docker compose build train
New-Item -ItemType Directory -Force data | Out-Null
docker run --rm --mount "type=bind,source=$($PWD.Path)/data,target=/app/data" dtd-ra4:local python -c "from torchvision.datasets import DTD; DTD(root='/app/data',split='train',partition=1,download=True)"
$env:DTD_DATA = "$($PWD.Path)/data"
```

Альтернативно скачайте архив DTD с официального сайта и распакуйте в структуру `data/dtd/dtd/images/<класс>/<файл>.jpg`. Повторно разделять изображения не нужно: программа читает сохранённый манифест, проверяет размеры выборок и RGB-хеши. Данные в Compose подключаются только для чтения.

## 1. Быстрая проверка сохранённых результатов

Из корня проекта:

```powershell
docker compose build train
docker compose run --rm train python -m src.verify
```

Скрипт без инференса пересчитает Accuracy и Macro F1 из CSV, проверит матрицы ошибок и SHA-256 зафиксированных файлов. Для прямой проверки на валидационных фотографиях (нужен датасет):

```powershell
docker compose run --rm train python -m src.evaluate --output checks/docker_val
```

`weights/texture.pt` — полная итоговая модель. `weights/base.pt` — исходная замороженная B0 с прежним классификатором для повторного обучения. Оба файла включены. Веса не скачиваются из интернета при старте. Используемая предобученная модель: [timm/efficientnet_b0.ra4_e3600_r224_in1k](https://huggingface.co/timm/efficientnet_b0.ra4_e3600_r224_in1k).

## 2. Запуск микросервиса

```powershell
$env:WEIGHTS = 'weights/texture.pt'
docker compose up --build -d api
curl.exe http://127.0.0.1:8000/health
```

Готовый сервис возвращает `ready: true`, `run: texture`, `classes: 47`, `device: cpu` и `task_id: offline-45189006b0594b7bbb38da061403644a`. Порт доступен на localhost. Swagger: http://127.0.0.1:8000/docs.

### Пример запроса

```powershell
$r = curl.exe -sS -F 'file=@demo/checker.png' http://127.0.0.1:8000/predict | ConvertFrom-Json
$r | Select-Object class, probability, task_id
@($r.probabilities.PSObject.Properties).Count
curl.exe -i -F 'file=@README.md' http://127.0.0.1:8000/predict
```

`POST /predict` принимает файл JPEG, PNG или WebP через `multipart/form-data` с полем `file`. Возвращает `class` (название класса), `probability` (softmax для выбранного класса), `probabilities` (словарь всех 47 классов), `task_id` (ID обучения). `demo/checker.png` — синтетический образец клетчатого узора, не входящий в DTD; конкретный ответ нужно проверить при запуске. Некорректное изображение возвращает HTTP 400; превышение заданных ограничений — 413; отсутствие обязательного поля — 422. `/health` возвращает 503 до готовности модели, 200 после загрузки. Остановка: `docker compose stop api`.

## 3. Воспроизведение обучения

```powershell
docker compose run --rm train python -m src.train_final --run docker1
```

Выберите уникальное имя запуска. Извлекаются признаки 24 представлений каждого обучающего снимка и обучается Linear методом L-BFGS с L2. Новый чекпойнт `weights/docker1.pt`, метрики в `checks/docker1/`, параметры и история в `runs/docker1/`, офлайн-сессия в `tracker/offline/`. Готовые веса `texture.pt` не перезаписываются. Для повторного запуска используйте другое имя. Кэш создаётся заново по умолчанию; `--cached` допустим только с проверенными признаками той же базы и разбиения.

`src.final_test` — однократная итоговая проверка зафиксированной модели, уже проведена. Для демонстрации пользуйтесь сохранёнными `checks/test_texture/`, не подбирайте параметры по Test. Повторный запуск с существующим итогом блокируется.

## 4. Эксперименты в ClearML

См. [CLEARML.md](CLEARML.md). Offline-сессии обучения и тестирования хранятся в `sessions/` исходного архива (передаются отдельно от Git). Импортировать их можно через установленный SDK в настроенном окружении: `python import_clearml.py`. В режиме Docker для импорта нужен локальный `clearml.conf`, подключённый только для чтения; не помещайте ключи в репозиторий. Прежние и исследовательские запуски описаны в отчёте, `prior/`, `study/summary.csv` и `study/confirmation.csv`. Графики финальной оптимизации построены по `runs/texture/history.json`.

## Структура проекта

| Файл / папка | Назначение |
|---|---|
| `src/core.py`, `split.json` | Общий конструктор B0, проверка данных, предобработка, метрики |
| `src/protocol.py` | Зафиксированные параметры обучения и инференса |
| `src/cache.py`, `src/augment.py`, `src/probe.py` | Извлечение и чтение признаков, аугментации |
| `src/compare.py`, `src/train_final.py` | Обучение линейного слоя, сборка полной модели |
| `src/evaluate.py`, `src/final_test.py`, `src/verify.py` | Оценка, сохранение и проверка результатов |
| `src/api.py`, `src/check_api.py` | HTTP API и локальная ASGI-проверка |
| `src/track.py` | Регистрация экспериментов |
| `study/` | Исследовательские запуски и выбор конфигурации |
| `runs/texture/`, `checks/`, `weights/` | Конфигурация, история, результаты, веса |
| `Dockerfile`, `compose.yaml`, `requirements.txt` | Среда исполнения и контейнеризация |

## Воспроизводимость и ограничения

Сохранённые результаты финального запуска получены в Windows, CUDA FP32. В исходной записи указан Pillow 13.0.0, Docker фиксирует Pillow 11.2.1: расхождения декодирования или численного округления при повторе возможны. Хеши проверяются, изменения исходного протокола не допускаются. Docker Compose и API следует проверять на целевой машине; успешная локальная ASGI-проверка сама по себе не подтверждает запуск нового контейнера. `checks/protocol.json` — контрольные суммы зафиксированного эксперимента; исходный `SHA256SUMS.txt` относится к первоначальному архиву до дополнения документации.

Результат предыдущей модели на Test был известен до новой серии; новая конфигурация выбиралась по Train CV и Validation и оценивалась на Test один раз после фиксации. Повторное использование Val ограничивает независимость её оценки. 47 классов описывают визуальные свойства, а не химический состав материала. Модель может путать похожие текстуры и всегда возвращает один из известных классов. Девять прямых проходов повышают стоимость инференса.

## Источники и самостоятельная реализация

- M. Cimpoi et al., [Describing Textures in the Wild](https://www.robots.ox.ac.uk/~vgg/data/dtd/), CVPR 2014 — датасет.
- M. Tan, Q. V. Le, [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946), ICML 2019 — готовая архитектура; реализация torchvision, предобученные веса RA4 из timm.
- M. Cimpoi et al., [Deep Filter Banks for Texture Recognition and Segmentation](https://arxiv.org/abs/1507.02620) — идея многомасштабных признаков.

В проекте реализованы фиксированное разбиение, проверка точных дубликатов, подготовка изображений и кэширование, обучение классификатора, многомасштабный инференс, расчёт метрик, журналирование и HTTP API. Архитектура B0 взята готовой.
