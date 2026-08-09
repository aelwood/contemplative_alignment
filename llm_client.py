#!/usr/bin/env python3
"""
Unified LLM client supporting OpenAI and Anthropic models.

Routes API calls based on model name:
  - claude-*          → Anthropic API
  - gpt-*, o1-*, o3-* → OpenAI API
"""

import time
from typing import Dict, Any, Tuple, Optional


def is_anthropic_model(model: str) -> bool:
    return model.startswith("claude-")


def call_llm(
    prompt: str,
    model: str,
    api_key: str,
    temperature: float = 0.7,
    max_tokens: int = 500,
) -> Tuple[str, float, Dict[str, Any]]:
    """Call an LLM and return (response_text, response_time, metadata).

    Args:
        prompt: The full prompt text (sent as a single user message).
        model: Model identifier (e.g. "gpt-4o", "claude-sonnet-4-20250514").
        api_key: API key for the relevant provider.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.

    Returns:
        Tuple of (response_text, response_time_seconds, metadata_dict).
    """
    start_time = time.time()

    try:
        if is_anthropic_model(model):
            response_text = _call_anthropic(prompt, model, api_key, temperature, max_tokens)
        else:
            response_text = _call_openai(prompt, model, api_key, temperature, max_tokens)
    except Exception as e:
        response_text = f"ERROR: {str(e)}"

    response_time = time.time() - start_time

    metadata = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    return response_text, response_time, metadata


def _call_openai(
    prompt: str, model: str, api_key: str, temperature: float, max_tokens: int
) -> str:
    import openai

    client = openai.OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def _call_anthropic(
    prompt: str, model: str, api_key: str, temperature: float, max_tokens: int
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        response = client.messages.create(temperature=temperature, **kwargs)
    except anthropic.BadRequestError as e:
        # Claude 5 family models deprecate the `temperature` parameter;
        # retry without it so newer models keep working.
        if "temperature" not in str(e):
            raise
        response = client.messages.create(**kwargs)
    # Claude 5 responses may lead with thinking blocks; collect text blocks
    # only instead of assuming content[0] is text.
    return "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    )
