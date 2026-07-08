from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        print(f"Загрузка модели эмбеддингов: {model_name}...")
        self.model = SentenceTransformer(model_name)

    def get_dense_embeddings(self, texts: list[str]) -> list[list[float]]:
        formatted_texts = [f"passage: {t}" for t in texts]

        embeddings = self.model.encode(formatted_texts,
                                       show_progress_bar=False)
        return embeddings.tolist()
