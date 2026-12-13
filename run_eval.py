from dotenv import load_dotenv
load_dotenv()
import time
import re
from langfuse import get_client, Evaluation
from main import ask, retriever, client

langfuse = get_client()
dataset = langfuse.get_dataset("faq-eval-v2")

def task(*, item, **kwargs):
    query = item.input["query"] if hasattr(item, "input") else item["input"]["query"]
    return ask(query)

def retrieval_hit(*, input, metadata, **kwargs):
    hits = retriever(input["query"], 5)
    hit = int(metadata["row"] in [m["row"] for _, m in hits])
    return Evaluation(name="retrieval_hit", value=hit)

JUDGE_MODEL = "openai/gpt-oss-20b"  # قاضی متفاوت از مدل تولیدکننده

def get_context(query, k=5):
    return "\n\n".join(
        f"question: {m['question']}\n text: {m['text']}"
        for _, m in retriever(query, k)
    )


def judge(prompt):
    time.sleep(12)
    r = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt + "\n\nفقط یک عدد از 1 تا 5 بنویس."}],
        temperature=0,
        max_tokens=8000,
        reasoning_effort= "low"
    )
    text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
    m = re.search(r"[1-5]", text)
    if not m:
        raise ValueError(f"judge returned no score: {text!r}")
    return int(m.group())

def correctness(*, input, output, expected_output, **kwargs):
    s = judge(
        "پاسخ مدل رو با پاسخ مرجع مقایسه کن. 5 یعنی از نظر معنایی کاملاً سازگار، "
        "1 یعنی غلط یا ناسازگار.\n\n"
        f"سوال: {input['query']}\n\nپاسخ مرجع: {expected_output}\n\nپاسخ مدل: {output}"
    )
    return Evaluation(name="correctness", value=s)

def answer_relevance(*, input, output, **kwargs):
    s = judge(
        "فقط بررسی کن پاسخ به سوال مربوطه و به خود سوال جواب می‌ده (درست یا غلط بودنش مهم نیست). "
        "5 یعنی کاملاً مستقیم به سوال پاسخ می‌ده، 1 یعنی نامرتبط.\n\n"
        f"سوال: {input['query']}\n\nپاسخ: {output}"
    )
    return Evaluation(name="answer_relevance", value=s)

def faithfulness(*, input, output, **kwargs):
    s = judge(
        "بررسی کن همه‌ی ادعاهای پاسخ فقط از روی متن‌های داده‌شده قابل استنتاجن. "
        "5 یعنی همه‌چیز در متن‌ها پشتیبانی می‌شه، 1 یعنی بخش مهمی از پاسخ از بیرون متن‌ها اومده. "
        "اگه پاسخ می‌گه «اطلاعاتی ندارم»، اون هم faithful حساب می‌شه (5).\n\n"
        f"متن‌ها:\n{get_context(input['query'])}\n\nپاسخ: {output}"
    )
    return Evaluation(name="faithfulness", value=s)

def context_relevance(*, input, **kwargs):
    s = judge(
        "بررسی کن متن‌های بازیابی‌شده چقدر برای جواب‌دادن به سوال مفیدن. "
        "5 یعنی اطلاعات لازم به‌خوبی تو متن‌هاست، 1 یعنی نامرتبطن.\n\n"
        f"سوال: {input['query']}\n\nمتن‌ها:\n{get_context(input['query'])}"
    )
    return Evaluation(name="context_relevance", value=s)

result = dataset.run_experiment(
    name="faq-rag-eval",
    run_name="row-chunking-k5-v2c",
    task=task,
    evaluators=[retrieval_hit, correctness, answer_relevance, faithfulness, context_relevance],
    max_concurrency=1,
)

print(result.format())
langfuse.flush()