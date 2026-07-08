from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance


class QdrantDB:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = "docmind_collection"

    def init_collection(self, vector_size: int = 384):
        """Создает коллекцию, если ее еще нет. 384 - размер вектора для e5-small."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size, 
                    distance=Distance.COSINE
                ),
            )
            print(f"[OK] Коллекция '{self.collection_name}' успешно создана!")
        else:
            print(f"[INFO] Коллекция '{self.collection_name}' уже существует.")
