# Gọi Gemini API — hướng dẫn tái sử dụng

Tài liệu này mô tả cách `responses_generation_pipeline` gọi Gemini API bằng
`urllib` thuần (không cần SDK `google-generativeai`), lấy JSON có cấu trúc
(structured output) và validate bằng Pydantic. Copy pattern này sang project
khác khi cần.

Nguồn tham khảo trong repo:
- [llm_client.py](../llm_client.py) — client gọi API (OpenAI + Gemini)
- [config.py](../config.py) — đọc config/env
- [structured_output.py](../structured_output.py) — các Pydantic schema
- [.env.example](../.env.example) — mẫu biến môi trường
- [engine.py](../engine.py) — nơi gọi `LLMClient.generate_json(...)`

## 1. Cấu hình (env)

```env
LLM_PROVIDER=gemini

# Dùng 1 trong 2 key này
GEMINI_API_KEY=your_gemini_api_key_here
# GOOGLE_API_KEY=your_gemini_api_key_here

GEMINI_MODEL=gemini-2.5-flash
GEMINI_API_BASE=https://generativelanguage.googleapis.com/v1beta

MAX_RETRIES=10
```

```python
# config.py
import os
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_BASE = os.getenv("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta")
MAX_RETRIES = 10
```

## 2. Định nghĩa schema đầu ra (Pydantic)

Gemini không có JSON-schema-strict như OpenAI's `response_format`, nên ta
tự validate lại bằng Pydantic sau khi parse JSON thô.

```python
# structured_output.py
from pydantic import BaseModel
from typing import List

class StringList(BaseModel):
    items: List[str]

class IntentResponses(BaseModel):
    intent: str
    entity: str = ""
    responses: List[str]

class BatchResponseList(BaseModel):
    intents: List[IntentResponses]
```

## 3. Gọi REST API bằng `urllib` (không cần SDK)

Endpoint: `POST {GEMINI_API_BASE}/models/{model}:generateContent`
Auth header: `X-goog-api-key: <API_KEY>`

```python
import json
from urllib import error as urlerror
from urllib import request as urlrequest

def call_gemini(system_prompt: str, user_input: str, api_key: str,
                 model: str, api_base: str):
    endpoint = f"{api_base}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key,
    }
    payload = {
        # System prompt tách riêng khỏi user content
        "system_instruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {"parts": [{"text": user_input}]},
        ],
        "generationConfig": {
            # Bắt Gemini trả JSON thuần (không kèm ```json ... ```)
            "responseMimeType": "application/json",
        },
    }

    req = urlrequest.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))
```

### Đọc response

```python
data = call_gemini(...)

# Bị chặn bởi safety filter?
if data.get("promptFeedback", {}).get("blockReason"):
    reason = data["promptFeedback"]["blockReason"]
    raise RuntimeError(f"Gemini blocked prompt: {reason}")

# Nội dung text nằm trong candidates[0].content.parts[].text
parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()

# Token usage
usage = data.get("usageMetadata", {})
prompt_tokens = usage.get("promptTokenCount", 0)
completion_tokens = usage.get("candidatesTokenCount", 0)
```

## 4. Parse + validate JSON

Gemini đôi khi vẫn bọc JSON trong code fence, hoặc trả sai hình dạng
(vd: trả thẳng list thay vì `{"items": [...]}`). Nên luôn:
1. Strip code fence nếu có.
2. `json.loads`, fallback bằng cách cắt từ `{` đầu tiên đến `}` cuối cùng.
3. "Normalize" JSON thô về đúng field mà Pydantic schema cần.
4. `model_validate(...)` để ép kiểu chắc chắn.

```python
def extract_json_payload(raw_text: str):
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise

def normalize_string_list(parsed_raw):
    # Gemini hay trả bare list thay vì {"items": [...]}
    if isinstance(parsed_raw, list):
        return {"items": [str(x) for x in parsed_raw if x is not None]}
    return parsed_raw

parsed_raw = extract_json_payload(text)
normalized = normalize_string_list(parsed_raw)
validated = StringList.model_validate(normalized).model_dump()
```

## 5. Retry + fallback model

- Retry cho lỗi `429` (quota) và `5xx` (server) với exponential backoff.
- Nếu model trả `404` (model không tồn tại/tên sai), tự động rớt xuống
  model dự phòng tiếp theo trong danh sách (vd `gemini-2.5-flash` →
  `gemini-flash-latest`).
- Có thể map alias tên model cũ/sai về tên đúng trước khi gọi.

```python
model_candidates = ["gemini-2.5-flash", "gemini-flash-latest"]

for attempt in range(MAX_RETRIES):
    active_model = model_candidates[0]
    try:
        data = call_gemini(system_prompt, user_input, api_key,
                            active_model, api_base)
        break
    except urlerror.HTTPError as e:
        if e.code == 404 and len(model_candidates) > 1:
            model_candidates.pop(0)  # thử model kế tiếp
            continue
        if e.code == 429 or e.code >= 500:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        raise  # lỗi 4xx khác (bad request, invalid key...) -> fail ngay
```

## 6. Cách dùng end-to-end (class gộp lại)

```python
class GeminiClient:
    def __init__(self, api_key, model, api_base, max_retries=10):
        self.api_key = api_key
        self.model = model
        self.api_base = api_base
        self.max_retries = max_retries

    def generate_json(self, system_prompt, user_input, schema_cls):
        for attempt in range(self.max_retries):
            try:
                data = call_gemini(system_prompt, user_input,
                                    self.api_key, self.model, self.api_base)
                if data.get("promptFeedback", {}).get("blockReason"):
                    return None, "blocked"

                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
                parsed = extract_json_payload(text)
                validated = schema_cls.model_validate(parsed).model_dump()
                return validated, None
            except urlerror.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    if attempt == self.max_retries - 1:
                        return None, f"HTTPError {e.code}"
                    time.sleep(2 ** attempt)
                    continue
                return None, f"HTTPError {e.code}: {e.read().decode(errors='ignore')}"


# Sử dụng
client = GeminiClient(
    api_key=os.getenv("GEMINI_API_KEY"),
    model="gemini-2.5-flash",
    api_base="https://generativelanguage.googleapis.com/v1beta",
)

result, err = client.generate_json(
    system_prompt="You are a helpful assistant that replies in strict JSON.",
    user_input="Give me 3 example greetings as JSON: {\"items\": [...]}",
    schema_cls=StringList,
)
```

## 7. Điểm khác biệt cần nhớ khi so với OpenAI

| Khía cạnh | OpenAI (Azure) | Gemini REST |
|---|---|---|
| SDK | `openai.AzureOpenAI` client | không cần SDK, dùng `urllib`/`requests` |
| Structured output | `response_format=PydanticModel` (strict) | chỉ `responseMimeType: application/json` (không strict) → phải tự validate + normalize |
| System prompt | `messages=[{"role": "system", ...}]` | field riêng `system_instruction` |
| Auth | `api_key` trong client | header `X-goog-api-key` |
| Refusal | `message.refusal` | `promptFeedback.blockReason` |
| Token usage | `response.usage.prompt_tokens/completion_tokens` | `usageMetadata.promptTokenCount/candidatesTokenCount` |
| Model không tồn tại | lỗi rõ ràng | trả `404`, nên có danh sách model fallback |

## 8. Checklist khi mang sang project khác

- [ ] Set `GEMINI_API_KEY` (hoặc `GOOGLE_API_KEY`) trong `.env`
- [ ] Định nghĩa Pydantic schema cho từng loại output mong muốn
- [ ] Viết hàm `normalize_for_schema` riêng nếu Gemini hay trả sai hình dạng cho schema đó (list thay vì object, key khác tên, v.v.)
- [ ] Có model fallback list phòng khi tên model đổi/deprecated
- [ ] Retry cho `429`/`5xx`, fail-fast cho `4xx` khác
- [ ] Check `promptFeedback.blockReason` trước khi parse content
