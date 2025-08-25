# libs/rag/ingestion_service.py
import os
import json
import weaviate
from .ingestion import ingest_local_pdf, chunk_documents
from .utils import generate_deterministic_uuid, calculate_file_hash

class IngestionService:
    """
    Handles the intelligent, content-aware ingestion of new documents.
    """
    def __init__(self, client: weaviate.Client):
        self.client = client
        self.collection_name = "Orion"
        self.manifest_path = "data/ingestion_manifest.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict:
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, 'r') as f:
                return json.load(f)
        return {}

    def _save_manifest(self):
        with open(self.manifest_path, 'w') as f:
            json.dump(self.manifest, f, indent=2)

    def ingest_document(self, file_path: str):
        """
        Main method to process a single document. It checks for duplicates
        before proceeding with ingestion.
        """
        print(f"\n--- Starting ingestion for {file_path} ---")
        file_hash = calculate_file_hash(file_path)

        if file_hash in self.manifest:
            print(f"Document with hash {file_hash[:8]}... has already been ingested. Skipping.")
            return

        # Proceed with ingestion for the new document
        try:
            orion_collection = self.client.collections.get(self.collection_name)
            documents = ingest_local_pdf(file_path)
            chunked_docs = chunk_documents(documents)

            objects_to_add = []
            for chunk in chunked_docs:
                identifier = f"{chunk.metadata['source']}-{chunk.metadata['page']}-{chunk.metadata['start_index']}"
                data_object = {
                    "text": chunk.page_content,
                    "source": os.path.basename(chunk.metadata.get("source", "Unknown")),
                    "page": chunk.metadata.get("page", 0)
                }
                objects_to_add.append(
                    weaviate.classes.data.DataObject(
                        properties=data_object,
                        uuid=generate_deterministic_uuid(identifier)
                    )
                )

            results = orion_collection.data.insert_many(objects_to_add)
            if results.has_errors:
                print("Errors occurred during ingestion:", results.errors)
            else:
                # If successful, add to manifest
                self.manifest[file_hash] = os.path.basename(file_path)
                self._save_manifest()
                print(f"Successfully ingested {os.path.basename(file_path)}. Manifest updated.")

        except Exception as e:
            print(f"An error occurred during ingestion of {file_path}: {e}")