# importing libs
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

from langfuse.openai import OpenAI
from langfuse import observe, get_client

df = pd.read_csv('data/faq_qa_pairs.csv')   # reading data
# cleaning data
df['answer'] = df['answer'].str.replace(r'^\s*پاسخ:\s*', '', regex=True).str.replace('\u200c', ' ', regex=False)

# loading model
model_name =  "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name, local_files_only=True)
print('model loaded successfully')


print(f'num of duplicates: {df.duplicated(subset='answer').sum()}')
df = df.drop_duplicates(subset='answer').reset_index(drop=True) # dropping duplicate answers


# chunking
def chunk_words(text, size=60, overlap=15):
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
    return chunks

# tokenizing
tok = model.tokenizer

def n_tokens(text):
    return len(tok.encode(text, add_special_tokens=True))

chunks = []
meta = []
for idx, row in df.iterrows():
    # row chunking
    q, a = row['question'], row['answer']
    full = f"{q}\n{a}"
    if n_tokens(full) <= model.max_seq_length:
        pieces = [a]
    else:
        pieces = chunk_words(a, size=40, overlap=10)
    for p in pieces:
        chunks.append(f"{q}\n{p}")
        meta.append({"row": idx, "question": q, "text": p})
embd = model.encode(chunks, normalize_embeddings=True)
print(f"chunks: {len(chunks)} from {len(df)} rows")

print(max(n_tokens(c) for c in chunks))



# faiss
index = faiss.IndexFlatIP(embd.shape[1]) # cosine sim
print(f'is trained: {index.is_trained}')
index.add(embd)
faiss.write_index(index, "faq.index")   # saving indexes
print(f'num of indx: {index.ntotal}')

# retrieving
@observe(name="retriever")
def retriever(query, k=5):
    query_emb = model.encode([query], normalize_embeddings=True)
    Scr, Ind = index.search(query_emb, k)
    return [(float(s), meta[i]) for s, i in zip(Scr[0], Ind[0])]

# groq api key & generation
client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",)

@observe(name="faq_rag")
def ask(query, k=5):
    context = '\n\n'.join(f"question: {m['question']}\n text: {m['text']}" for _, m in retriever(query, k))
    chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "system", "content":
             "تو دستیار پاسخ به سوالات متداول هستی. فقط بر اساس متن‌های "
             "داده‌شده و به فارسی جواب بده. اگه جواب توی متن‌ها نبود، "
             "بگو اطلاعاتی در این مورد ندارم."},
        {"role": "user", "content":f"سوال: {query}, متن ها: {context}"
        }
    ],
    model="qwen/qwen3.8-27b",
)

    return chat_completion.choices[0].message.content


if __name__ == "__main__":
    queryy = 'شرکت‌های غیردانش‌بنیان از چه خدماتی می‌توانند استفاده کنند؟'
    print(ask(queryy))
    get_client().flush()