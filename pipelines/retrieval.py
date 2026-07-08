import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.embeddings import EmbeddingModel
from core.qdrant_client import QdrantDB
from sentence_transformers import CrossEncoder

class Retriever:
    def __init__(self):
        self.db = QdrantDB()
        self.embedder = EmbeddingModel()
        
        print("Загрузка Cross-Encoder модели для реранкинга...")
        self.reranker = CrossEncoder('BAAI/bge-reranker-v2-m3')

    def search(self, query: str, top_k: int = 10, final_top_k: int = 3):
        print(f"\n[1/3] Векторный поиск в Qdrant по запросу: '{query}'")
        query_vector = self.embedder.get_dense_embeddings([f"query: {query}"])[0]
        
        # Первичный поиск (Dense Retrieval)
        response = self.db.client.query_points(
            collection_name=self.db.collection_name,
            query=query_vector,
            limit=top_k
        )
        search_results = response.points
        
        if not search_results:
            print("Ничего не найдено.")
            return []
            
        print(f"[2/3] Найдено {len(search_results)} кандидатов. Запуск Cross-Encoder...")
        
        pairs = []
        docs = []
        for hit in search_results:
            text = hit.payload.get("text", "")
            docs.append(hit)
            pairs.append([query, text])
            
        scores = self.reranker.predict(pairs)
        
        reranked_docs = []
        for doc, score in zip(docs, scores):
            reranked_docs.append({
                "id": doc.id,
                "text": doc.payload.get("text", ""),
                "source": doc.payload.get("source", "Неизвестно"),
                "page": doc.payload.get("page", 1),
                "qdrant_score": doc.score,
                "rerank_score": float(score)
            })
            
        reranked_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        final_docs = reranked_docs[:final_top_k]
        print(f"[3/3] Реранкинг завершен. Выбрано {len(final_docs)} лучших фрагментов.\n")
        
        return final_docs

if __name__ == "__main__":
    retriever = Retriever()
    
    # Тестовый запрос
    query = "Из каких частей состоит архитектура RAG?"
    results = retriever.search(query)
    
    print("================ РЕЗУЛЬТАТЫ ПОИСКА ================")
    for i, res in enumerate(results):
        print(f"\n--- Место #{i+1} ---")
        # Выводим первые 150 символов текста для компактности
        text_preview = res['text'][:150].replace('\n', ' ') + "..."
        print(f"Текст: {text_preview}")
        print(f"Источник: {res['source']} (Стр. {res['page']})")
        print(f"Оценка Qdrant (Cosine): {res['qdrant_score']:.4f}")
        print(f"Оценка Cross-Encoder: {res['rerank_score']:.4f}")