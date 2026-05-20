from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "verified_claims"

class QdrantService:
    def __init__(self):
        self.client = QdrantClient(url=QDRANT_URL)
        self._ensure_collection()

    def _ensure_collection(self):
        collections = self.client.get_collections().collections
        exists = any(col.name == COLLECTION_NAME for col in collections)
        
        if not exists:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

    def insert_claim(self, claim_id: str, vector: list[float], payload: dict):
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                {
                    "id": claim_id,
                    "vector": vector,
                    "payload": payload
                }
            ]
        )

    def search_similar_claims(self, vector: list[float], limit: int = 5):
        return self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vector,
            limit=limit
        )

qdrant_service = QdrantService()
