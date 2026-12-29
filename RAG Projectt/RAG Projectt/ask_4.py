import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
emb_api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
emb_base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL")
emb_client = OpenAI(api_key=emb_api_key, base_url=emb_base_url)

llm_client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))
embedding_model = os.getenv("EMBEDDING_MODEL")
llm_model = os.getenv("LLM_MODEL")
prefix = os.getenv("QUERY_PREFIX", "")

INSTRUCTION = (
    "Отвечай на русском языке кратко. "
    "Если даны фрагменты, отвечай только по ним и указывай id фрагмента в квадратных скобках. "
    "Если во фрагментах не хватает сведений, скажи, каких именно. "
    "Если фрагментов нет, отвечай по своим знаниям."
)


def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def ask_model(text):
    response = llm_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=800,
    )
    usage = response.usage.total_tokens if response.usage else 0
    print("(токенов на запрос и ответ:", usage, ")")
    return response.choices[0].message.content


with open("index.json", encoding="utf-8") as file:
    records = json.load(file)

question = input("Введите вопрос: ")

response = emb_client.embeddings.create(model=embedding_model, input=prefix + question)
question_vector = response.data[0].embedding

results = []
for record in records:
    score = cosine(question_vector, record["embedding"])
    results.append((score, record))

results.sort(key=lambda item: item[0], reverse=True)
top = results[:3]

print("\nНайденные фрагменты:")
fragments = []
top_lines = []
for score, record in top:
    print(f"\n{record['id']}  оценка: {score:.3f}")
    print("Источник:", record["source"])
    print("Текст:", record["text"])
    fragments.append(f"[{record['id']}] {record['text']}")
    top_lines.append(f"- {record['id']} ({score:.3f}): {record['text']}")

rag_text = "Фрагменты:\n" + "\n\n".join(fragments) + "\n\nВопрос: " + question
print("\n--- Запрос к модели ---")
print(rag_text)

print("\n--- С RAG ---")
answer_rag = ask_model(rag_text)
print(answer_rag)

print("\n--- Без RAG ---")
answer_no_rag = ask_model(question)
print(answer_no_rag)

report_path = "report.txt"
file_existed = os.path.exists(report_path)

entry = (
    "========================================\n"
    f"Вопрос: {question}\n"
    "Топ-3:\n"
    + "\n".join(top_lines)
    + "\n\nС RAG:\n"
    + answer_rag
    + "\n\nБез RAG:\n"
    + answer_no_rag
    + "\n"
)

if file_existed:
    with open(report_path, "a", encoding="utf-8") as report_file:
        report_file.write("\nФайл уже существует\n")
        report_file.write(entry)
else:
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write(entry)
