import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
emb_api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
emb_base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL")
emb_client = OpenAI(api_key=emb_api_key, base_url=emb_base_url)
model = os.getenv("EMBEDDING_MODEL")
prefix = os.getenv("DOCUMENT_PREFIX", "")

with open("corpus.json", encoding="utf-8") as file:
    records = json.load(file)

for record in records:
    response = emb_client.embeddings.create(model=model, input=prefix + record["text"])
    record["embedding"] = response.data[0].embedding
    print(record["id"], "готово, токенов:", response.usage.prompt_tokens)

with open("index.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False)

dimensions = {len(record["embedding"]) for record in records}
print("Записей:", len(records))
print("Размерности векторов:", dimensions)
