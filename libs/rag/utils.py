# libs/rag/utils.py
import uuid
import hashlib

def generate_deterministic_uuid(content: str) -> str:
    """
    Generates a deterministic UUID5 from a given string content.
    The same input content will always produce the same UUID.
    """
    namespace = uuid.NAMESPACE_DNS
    content_hash = hashlib.sha1(content.encode('utf-8')).hexdigest()
    return str(uuid.uuid5(namespace, content_hash))

def calculate_file_hash(file_path: str) -> str:
    """
    Calculates the SHA-256 hash of a file.
    """
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()