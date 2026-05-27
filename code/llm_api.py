# C:\Users\18449\PycharmProjects\PythonProject\llm_api.py
import re
import time
import traceback
from openai import OpenAI
from model_config import DEFAULT_MODEL

# 这里直接填老师给你的第三方 API key
API_KEY = "sk-m0mwP6BZ9gwkjPq40997Ea28F25c4657B426B1Eb0b7b03Af"

# 第三方 base_url，不再走本地 relay
BASE_URL = "https://api.ai-gaochao.cn/v1"

MODEL = DEFAULT_MODEL
TEMPERATURE_DEFAULT = 0.5
TOP_P_DEFAULT = 1.0
MAX_TOKENS_DEFAULT = 1500

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=120.0,
)


def _clean_markdown(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^(#{1,6})\s*", "", text, flags=re.M)
    text = re.sub(r"^[-_*]{3,}\s*$", "", text, flags=re.M)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def call_llm(
    prompt: str,
    model: str = MODEL,
    temp: float = TEMPERATURE_DEFAULT,
    top_p: float = TOP_P_DEFAULT,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    clean_md: bool = False
) -> str:
    max_retries = 3
    sleep_sec = 3.0

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                top_p=top_p,
                max_tokens=max_tokens,
            )

            if not resp or not resp.choices:
                return ""

            content = resp.choices[0].message.content or ""
            return _clean_markdown(content) if clean_md else content

        except Exception:
            traceback.print_exc()
            if attempt == max_retries:
                return ""
            time.sleep(sleep_sec)

    return ""