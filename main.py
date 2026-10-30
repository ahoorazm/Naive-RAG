# importing libs
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd

df = pd.read_csv('data/faq_qa_pairs.csv')   # reading data
# cleaning data
df['answer'] = df['answer'].str.replace(r'^\s*پاسخ:\s*', '', regex=True).str.replace('\u200c', ' ', regex=False)

# loading model
model_name =  "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name, local_files_only=True)
print('model loaded successfully')


print(df.duplicated(subset='answer').sum())
df = df.drop_duplicates(subset='answer').reset_index(drop=True) # dropping duplicate answers
