from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from langfuse import get_client

df = pd.read_csv('data/faq_qa_pairs.csv')
df['answer'] = df['answer'].str.replace(r'^\s*پاسخ:\s*', '', regex=True).str.replace('\u200c', ' ', regex=False)
df = df.drop_duplicates(subset='answer').reset_index(drop=True)

langfuse = get_client()
langfuse.create_dataset(name="faq-eval")

for idx, row in df.sample(25, random_state=42).iterrows():
    langfuse.create_dataset_item(
        dataset_name="faq-eval",
        input={"query": row["question"]},
        expected_output=row["answer"],
        metadata={"row": int(idx)},
    )

langfuse.flush()