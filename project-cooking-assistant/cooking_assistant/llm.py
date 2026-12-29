import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)  # .env wins over stale shell variables

MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
# DeepSeek list prices (USD per 1M tokens, cache miss) used for the cost chart
PRICE_IN, PRICE_OUT = 0.28, 0.42

_client = None


def client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                         base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))
    return _client


def chat(prompt, temperature=0.0):
    resp = client().chat.completions.create(
        model=MODEL, temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    u = resp.usage
    cost = (u.prompt_tokens * PRICE_IN + u.completion_tokens * PRICE_OUT) / 1e6
    return resp.choices[0].message.content, {
        "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "cost": cost,
    }


def parse_json(text):
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    return json.loads(m.group(0) if m else text)
