import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import uuid
from typing import List, Dict, Any
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter

from core.embeddings import EmbeddingModel
from core.qdrant_client import QdrantDB
from qdrant_client.models import PointStruct

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class DocumentProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len
        )
        
        self.md_splitter = MarkdownTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    def parse_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        documents = []
        file_name = os.path.basename(file_path)
        try:
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    documents.append({
                        "text": text,
                        "metadata": {"source": file_name, "page": page_num + 1}
                    })
            doc.close()
        except Exception as e:
            print(f"Ошибка при парсинге PDF {file_name}: {e}")
        return documents

    def parse_txt_or_md(self, file_path: str) -> List[Dict[str, Any]]:
        file_name = os.path.basename(file_path)
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            return [{
                "text": text,
                "metadata": {"source": file_name, "page": 1}
            }]
        except Exception as e:
            print(f"Ошибка при парсинге файла {file_name}: {e}")
            return []

    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        _, ext = os.path.splitext(file_path.lower())
        
        if ext == '.pdf':
            raw_docs = self.parse_pdf(file_path)
        elif ext in ['.txt', '.md']:
            raw_docs = self.parse_txt_or_md(file_path)
        else:
            print(f"Неподдерживаемый формат файла: {ext}")
            return []
            
        chunks_with_metadata = []
        splitter = self.md_splitter if ext == '.md' else self.text_splitter
        
        for doc in raw_docs:
            split_texts = splitter.split_text(doc["text"])
            for i, chunk_text in enumerate(split_texts):
                chunks_with_metadata.append({
                    "text": chunk_text,
                    "metadata": {**doc["metadata"], "chunk_id": i}
                })
        return chunks_with_metadata


class IngestionPipeline:
    def __init__(self):
        self.processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
        self.embedder = EmbeddingModel()
        self.db = QdrantDB()
        # Инициализируем коллекцию при создании пайплайна
        self.db.init_collection()

    def run(self, file_path: str):
        print(f"\n[1/3] Начинаем обработку файла: {file_path}")
        chunks = self.processor.process_file(file_path)
        
        if not chunks:
            print("Файл пуст или произошла ошибка при чтении.")
            return

        print(f"[2/3] Файл разбит на {len(chunks)} чанков. Генерация эмбеддингов...")
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedder.get_dense_embeddings(texts)

        print("[3/3] Сохранение векторов и метаданных в Qdrant...")
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point_id = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "text": chunk["text"],
                        **chunk["metadata"]
                    }
                )
            )

        self.db.client.upsert(
            collection_name=self.db.collection_name,
            points=points
        )
        print(f"Успешно загружено {len(points)} векторов в Qdrant!\n")


if __name__ == "__main__":
    test_file = "data/test.txt"
    if not os.path.exists(test_file):
        os.makedirs("data", exist_ok=True)
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("RAG архитектура состоит из двух частей: Retriever и Generator. " * 15)
    
    pipeline = IngestionPipeline()
    pipeline.run(test_file)