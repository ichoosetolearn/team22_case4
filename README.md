# Кейс 4. Интеллектуальная система поиска и ответов по базе знаний (RAG) с внешним источником

## Архитектура

```
┌──────────────┐       ┌────────────────────────────────────────────┐
│   Клиент     │─────▶│              FastAPI-сервис                │
└──────────────┘       │  /health  /index  /ask                     │
                       └──────────────┬─────────────────────────────┘
                                      │
              ┌───────────────────────┼────────────────────────┐
              ▼                       ▼                        ▼
     ┌─────────────────┐    ┌──────────────────┐    ┌───────────────────┐
     │  Индексация     │    │  Retrieval       │    │  Generation       │
     │  loader →       │    │  BM25 (baseline) │    │  LLMClient        │
     │  chunker →      │    │  Vector (main)   │    │  OpenAI-совмес.   │
     │  store          │    │                  │    │  HTTP API         │
     └────────┬────────┘    └──────────────────┘    └───────────────────┘
              │
              ▼
     ┌─────────────────┐    ┌──────────────────┐
     │  INDEX_DIR      │    │  External        │
     │  chunks.json    │    │  WikipediaAdapter│
     │  embeddings.npy │    │  MediaWiki API   │
     │  meta.json      │    └──────────────────┘
     └─────────────────┘
```

## Требования  
Сервис ожидает OpenAI-совместимый endpoint. Использовался `llama-cpp-python`.
Сервис тестировался с моделями Qwen2.5 Instruct GUFF 0.5B, 1.5B, 3B и 7B.  

---

## Установка

```bash
# 1. Клонирование репозитория
git clone https://github.com/ichoosetolearn/team22_case4
cd team22_case4

# 2. Виртуальное окружение
python -m venv .venv
source .venv/bin/activate

# 3. Зависимости
pip install -r requirements.txt

# 4. Конфигурационный файл
cp .env.example .env

# 5. RAG-сервис
uvicorn app.main:app --host 0.0.0.0 --port 8000 &

# 6. Индексация
curl -X POST http://localhost:8000/index \
     -H "Content-Type: application/json" -d '{}'
     
     или с указанием пути к документам
     
curl -X POST http://localhost:8000/index \
     -H "Content-Type: application/json" -d '{"data_dir": "./путь/к/папке/с/документами/"}'

# 7. Проверка готовности
curl http://localhost:8000/health

```

---

## Внешний источник

В качестве внешнего источника используется **Википедия** через MediaWiki API (`ru.wikipedia.org`).

---

## Оценка качества

Скрипт оценки реализован в Jupyter-ноутбуке `evaluate.ipynb`.

### Метрики поиска

- **HitRate@k** 
- **Recall@k** 
- **MRR** 

### Метрики генерации

- **Token F1** 
- **ROUGE-L** 
- **Semantic similarity** 

### Сравнение baseline (BM25) и векторного поиска (cointegrated/rubert-tiny2)


```

| Метрика   | BM25  | rubert-tiny2 |
|-----------|-------|--------------|
| HitRate@5 | 0.800 | 0.633        |
| Recall@5  | 0.750 | 0.600        |
| MRR       | 0.678 | 0.454        |

```

### Типичные ошибки

Примеры ошибок, приведенные в презентации, взяты для модели qwen2.5-7b-instruct-q3_k_m.gguf.
Типичные ошибки:
- контекстный поиск не находит документов (нет правильных документов в top-5)
- документы найдены, но сгенерирован некорректный ответ
- иероглифы в ответе

---

## Структура проекта

```
team22_case4/
├── README.md
├── requirements.txt
├── .env.example
├── app/
│   ├── config.py                # настройки (pydantic-settings)
│   ├── schemas.py               # Pydantic-модели запросов/ответов
│   ├── service.py               # RAGService: индексация, поиск, генерация
│   ├── main.py                  # FastAPI-приложение
│   ├── indexing/
│   │   ├── loader.py            # чтение DOCX, doc_id
│   │   ├── chunker.py           # разбиение на фрагменты
│   │   └── store.py             # сохранение/загрузка индекса
│   ├── retrieval/
│   │   ├── vector_retriever.py  # поиск по эмбеддингам
│   │   └── bm25_retriever.py    # лексический baseline
│   ├── generation/
│   │   └── llm_client.py        # OpenAI-совместимый клиент
│   └── external/
│       └── wikipedia.py         # адаптер к MediaWiki API
├── evaluate.ipynb               # интерактивная оценка 

```

---

## Ограничения

- **Качество ответа зависит от LLM.** При использовании Qwen2.5 0.5b ответы часто бессмысленные и с выдуманными фактами. Qwen2.5 3b - уже требуется GPU, чтобы укладываться в лимит 60 сек. 
- **Выход за пределы заданных таймингов.** Эксперимент проведен без ограничения времени генерации, т. к. много вопросов не попадало в заданное ограничение 60 сек.

