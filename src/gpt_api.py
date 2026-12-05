import json
import os
import requests
from openai import OpenAI

API_KEY = os.getenv("API_KEY", "")
HTTP_URL = os.getenv("HTTP_URL", "https://api.openai.com/v1/chat/completions")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

print(f"Using API Key: {API_KEY[:4]}...{API_KEY[-4:]} | HTTP_URL: {HTTP_URL} | MODEL_NAME: {MODEL_NAME}")

def call_openrouter_api(
    messages: list,
    model: str = MODEL_NAME,
    reasoning_enabled: bool = False,
):
    if not API_KEY:
        raise RuntimeError("OpenAI API key is not set.")

    payload = {
        "model": model,
        "messages": messages,
    }

    response = requests.post(
        url=HTTP_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )

    if not response.ok:
        raise RuntimeError(
            f"OpenAI API error {response.status_code}: "
            f"{response.text[:1000]}"
        )

    response_data = response.json()

    try:
        return response_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(
            f"Unexpected OpenAI response: {response_data}"
        ) from error
