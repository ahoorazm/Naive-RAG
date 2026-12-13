from dotenv import load_dotenv
load_dotenv()

import os, re, json
from openai import OpenAI
from langfuse import get_client

langfuse = get_client()
llm = OpenAI(api_key=os.environ["GROQ_API_KEY"],
             base_url="https://api.groq.com/openai/v1")

items = langfuse.get_dataset("faq-eval").items
questions = [it.input["query"] for it in items]

prompt = (
    "هر سوال زیر را با کلمات و ساختار کاملاً متفاوت بازنویسی کن، مثل کاربری "
    "که سوال را از خودش و غیررسمی‌تر می‌پرسد. معنی باید دقیقاً همان بماند و "
    "عبارت‌های کلیدی سوال اصلی تا حد ممکن کپی نشوند. "
    "فقط یک آرایه‌ی JSON از رشته‌ها، با همان تعداد و همان ترتیب، برگردان.\n\n"
    + json.dumps(questions, ensure_ascii=False)
)

r = llm.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.7,
    max_tokens=5000,
)
text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
paraphrased = json.loads(re.search(r"\[.*\]", text, flags=re.S).group())
assert len(paraphrased) == len(items), "تعداد سوال‌ها برابر نیست"

# قبل از ساخت، چشمی چک کن
for old, new in zip(questions, paraphrased):
    print(f"- {old}\n  → {new}\n")

langfuse.create_dataset(name="faq-eval-v2")
for it, new_q in zip(items, paraphrased):
    langfuse.create_dataset_item(
        dataset_name="faq-eval-v2",
        input={"query": new_q},
        expected_output=it.expected_output,
        metadata=it.metadata,
    )
langfuse.flush()
