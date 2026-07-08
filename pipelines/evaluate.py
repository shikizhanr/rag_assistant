import os
import sys
import pandas as pd
from unittest.mock import MagicMock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Mock the langchain_community.chat_models.vertexai module to avoid import errors
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision
)

# Импортируем классы для работы с локальной Ollama
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

def run_evaluation():
    print("\n=== Запуск эвалюации RAG-системы через RAGAS (Локально) ===")
    
    print("Подключение к локальному LLM-судье (Ollama)...")
    local_llm = ChatOllama(model="qwen2.5:7b-instruct")
    
    local_embeddings = OllamaEmbeddings(model="qwen2.5:7b-instruct")
    
    test_data = {
        "user_input": [
            "Какая векторная база данных используется в DocMind?",
            "Какие технологии обеспечивают поиск в сервисе?"
        ],
        "response": [
            "В системе DocMind используется векторная база данных Qdrant для хранения эмбеддингов.",
            "Поиск обеспечивается гибридным подходом и реранкингом через Cross-Encoder."
        ],
        "retrieved_contexts": [
            ["DocMind использует векторную базу данных Qdrant для эффективного кэширования и поиска эмбеддингов чанков."],
            ["Для достижения максимальной точности в DocMind применяется Hybrid Search и перерасчет релевантности через модели Cross-Encoder."]
        ],
        "reference": [
            "DocMind работает на базе данных Qdrant.",
            "В проекте используется гибридный поиск и реранкер Cross-Encoder."
        ]
    }
    
    dataset = Dataset.from_dict(test_data)
    
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                context_recall,
                context_precision
            ],
            llm=local_llm,
            embeddings=local_embeddings
        )
        
        print("\n================ РЕЗУЛЬТАТЫ ОЦЕНКИ RAGAS ================")
        df = result.to_pandas()
        print(df.mean(numeric_only=True))
        
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/evaluation_report.csv", index=False, encoding="utf-8")
        print("\n[OK] Детальный отчет успешно сохранен в 'data/evaluation_report.csv'")
        
    except Exception as e:
        print(f"\n[Ошибка при оценке] {e}")

if __name__ == "__main__":
    run_evaluation()