# DocMind — Локальная Кросс-языковая RAG-система
DocMind — это умный корпоративный ассистент, реализующий архитектуру двухэтапного гибридного поиска (Two-Stage Retrieval) по локальной документации.

## Требования к окружению
Перед запуском убедитесь, что на компьютере установлены:

1. Python 3.10+

2. Docker Desktop (должен быть запущен)

3. Ollama (для запуска локальной LLM)

## Пошаговое руководство по запуску с нуля

### Шаг 1: Qdrant

1. Откройте терминал (PowerShell) и выполните команду для скачивания и запуска Qdrant:

```PowerShell
docker run -d -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant
```
- Проверьте, что база доступна, перейдя в браузере по адресу: http://localhost:6333/dashboard.


### Шаг 2: Подготовка локальной нейросети (Ollama)
Для генерации ответов и проведения независимой оценки качества система использует модель Qwen 2.5.

1. Убедитесь, что приложение Ollama запущено (иконка отображается в трее Windows).

2. Откройте терминал и скачайте инструктивную версию модели:

```PowerShell
ollama run qwen2.5:7b-instruct
```

### Шаг 3: Настройка виртуального окружения Python
1. Откройте папку проекта в VS Code.

2. Откройте встроенный терминал и создайте чистое виртуальное окружение:

```PowerShell
python -m venv venv
```

3. Активируйте его:

```PowerShell
.\venv\Scripts\activate
```

4. Установите все необходимые библиотеки:

```PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Шаг 4: Запуск Бэкенда (FastAPI)

- Откройте файл api/main.py и запустите удобным способом (F5 или через терминал)

### Шаг 5: Запуск Веб-интерфейса (Streamlit)

В новом терминате активируйте виртуальное окружение `.\venv\Scripts\activate` и запустите интерфейс 
```
streamlit run frontend/app.py
```

# Структура проекта

```
rag_assistant/
├── .venv/                 # Виртуальное окружение Python
├── api/
│   └── main.py            # FastAPI сервер, оркестрация RAG и Стриминг
├── frontend/
│   └── app.py             # Интерфейс чата на Streamlit
├── pipelines/
│   ├── ingestion.py       # Загрузка, чанкинг документов и отправка в Qdrant
│   ├── retrieval.py       # Двухэтапный мультиязычный поиск + Reranking
│   └── evaluate.py        # Локальный контроль качества системы через RAGAS
├── data/                  # Локальное хранилище загружаемых файлов
└── requirements.txt       # Список зависимостей проекта
```


# Evaluate
Для локального запуска тестов качества (вычисления метрик Faithfulness, Context Recall и Context Precision) выполните:
```
.\venv\Scripts\python.exe pipelines/evaluate.py
```
Результаты будут выведены в консоль и сохранены в файл data/evaluation_report.csv