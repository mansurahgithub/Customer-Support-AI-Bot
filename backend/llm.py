import os
import json
import requests
from typing import List, Dict
from pathlib import Path
from dotenv import load_dotenv, dotenv_values

# Load environment variables from backend/.env when present.
ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=ENV_PATH)

SARVAM_API_URL = "https://api.sarvam.ai/v1/chat/completions"
SARVAM_MODEL = "sarvam-105b"  # Update to correct model name from Sarvam docs


def build_context(retrieved_docs: List[Dict]) -> str:
    """Format retrieved documents into a concise context string."""
    parts = []
    for doc in retrieved_docs:
        issues_str = "\n  - ".join(doc.get("relevant_issues", [])[:5])
        solutions_str = "\n  - ".join(doc.get("relevant_solutions", [])[:5])
        sample_responses = "\n  - ".join(doc.get("sample_responses", [])[:2])
        parts.append(
            f"[{doc['title']}]\n"
            f"Known Issues:\n  - {issues_str}\n"
            f"Standard Solutions:\n  - {solutions_str}\n"
            f"Sample Responses:\n  - {sample_responses}"
        )
    return "\n\n".join(parts)


def strict_prompt(docs_context: str, complaint: str) -> str:
    return f"""You are a professional customer support assistant for an Indian e-commerce company.
Use ONLY the provided policy context below. Do not add assumptions or information not in the context.
Be direct, concise, and policy-accurate.

Policy Context:
{docs_context}

Customer Issue:
{complaint}

Give a clear and concise policy-based response in 10 sentences."""


def friendly_prompt(docs_context: str, complaint: str) -> str:
    return f"""You are a warm, empathetic customer support agent for an Indian e-commerce company.
Use the policy context to guide your response, but speak in a friendly and reassuring tone.
Show understanding for the customer's inconvenience.

Policy Context:
{docs_context}

Customer Issue:
{complaint}

Respond empathetically in 2-4 sentences, making the customer feel heard and helped."""


FALLBACK_PROMPT = """No relevant policy found for this query.
Respond with: 'We understand your concern. This issue requires specialized attention. Please escalate this to our senior support team who will assist you within 24 hours.'"""

FALLBACK_RESPONSE = (
    "We understand your concern. This issue requires specialized attention. "
    "Please escalate this to our senior support team who will assist you within 24 hours."
)


def _normalize_key(value: str) -> str:
    return (value or "").strip().strip('"').strip("'")


def _get_api_key() -> str:
    env_key = _normalize_key(os.getenv("SARVAM_API_KEY", ""))
    if env_key:
        return env_key

    file_values = dotenv_values(ENV_PATH)
    return _normalize_key(file_values.get("SARVAM_API_KEY", ""))


def _has_valid_api_key(api_key: str) -> bool:
    if not api_key:
        return False
    invalid_values = {"YOUR_SARVAM_API_KEY", "your_sarvam_api_key_here"}
    return api_key not in invalid_values


def _extract_ai_text(data: Dict) -> str:
    """
    Extract assistant text robustly from chat-completion style payloads.
    Returns empty string when no usable text is present.
    """
    choices = data.get("choices") or []
    if not choices:
        return ""

    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")

    if isinstance(content, str):
        return content.strip()

    # Some APIs return content as a structured list of parts.
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                part_text = part.get("text")
                if isinstance(part_text, str) and part_text.strip():
                    text_parts.append(part_text.strip())
        return " ".join(text_parts).strip()

    return ""


def generate_response(
    complaint: str,
    retrieved_docs: List[Dict],
    mode: str = "strict",
    fallback: bool = False
) -> Dict:
    """
    Call Sarvam AI API with the appropriate prompt and parameters.
    Returns response text, prompt used, and parameters.
    """

    # Fallback mode
    if fallback:
        return {
            "response": FALLBACK_RESPONSE,
            "prompt_used": FALLBACK_PROMPT,
            "parameters": {"temperature": 0.0, "max_tokens": 100, "mode": "fallback"}
        }

    docs_context = build_context(retrieved_docs)

    if mode == "strict":
        prompt = strict_prompt(docs_context, complaint)
        temperature = 0.2
        max_tokens = 150
    else:  # friendly
        prompt = friendly_prompt(docs_context, complaint)
        temperature = 0.7
        max_tokens = 200

    api_key = _get_api_key()
    if not _has_valid_api_key(api_key):
        raise RuntimeError(
            "SARVAM_API_KEY is missing or invalid. Set it in backend/.env or environment variables."
        )

    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": SARVAM_MODEL,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        response = requests.post(SARVAM_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        ai_response = _extract_ai_text(data)
        print(ai_response)
        if not ai_response:
            ai_response = _local_fallback(retrieved_docs, mode)

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else None
        if status_code in (401, 403):
            raise RuntimeError(
                "Sarvam API authentication failed. Check SARVAM_API_KEY and API permissions."
            ) from e
        ai_response = _local_fallback(retrieved_docs, mode)
    except requests.exceptions.RequestException:
        # Graceful fallback if API is unavailable
        ai_response = _local_fallback(retrieved_docs, mode)
    except Exception:
        # Defensive fallback for unexpected response shapes/parsing errors.
        ai_response = _local_fallback(retrieved_docs, mode)

    return {
        "response": ai_response,
        "prompt_used": prompt,
        "parameters": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "mode": mode,
            "model": SARVAM_MODEL
        }
    }


def _local_fallback(retrieved_docs: List[Dict], mode: str) -> str:
    """
    Local fallback response when Sarvam API is unavailable.
    Uses sample responses from the retrieved documents.
    """
    if not retrieved_docs:
        return FALLBACK_RESPONSE

    sample = retrieved_docs[0].get("sample_responses", [])
    if not sample:
        return FALLBACK_RESPONSE

    base = sample[0]

    if mode == "friendly":
        return (
            f"We're really sorry to hear about this! 😊 {base} "
            f"Please don't hesitate to reach out if you need further assistance — we're here to help!"
        )
    return base
