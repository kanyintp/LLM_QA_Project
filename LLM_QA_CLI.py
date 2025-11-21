#!/usr/bin/env python3
"""
LLM_QA_CLI.py
Simple CLI that:
 - accepts a natural-language question
 - preprocesses it (lowercase, tokenize, punctuation removal)
 - constructs a prompt and sends to LLM (OpenAI by default)
 - prints the LLM answer
Requirements: set environment variable OPENAI_API_KEY (or modify to use another provider)
"""

import os
import re
import sys
import json
import time
import argparse

try:
    import openai
except ImportError:
    print("Missing dependency: openai. Install with `pip install openai`")
    sys.exit(1)

# ---- Config ----
DEFAULT_MODEL = "gpt-3.5-turbo"  # change if you have another model
openai.api_key = os.getenv("OPENAI_API_KEY")

if not openai.api_key:
    print("Warning: OPENAI_API_KEY not found in environment. Set it or the script will error on request.")

# ---- Preprocessing ----
def preprocess(text: str) -> dict:
    """
    Basic preprocessing:
     - lowercase
     - remove punctuation (keeps alphanumerics and spaces)
     - tokenize by whitespace
    Returns dict with original, processed, tokens.
    """
    original = text.strip()
    lowered = original.lower()
    # remove punctuation (keep letters, numbers, whitespace)
    processed = re.sub(r"[^a-z0-9\s]", "", lowered)
    # normalize spaces
    processed = re.sub(r"\s+", " ", processed).strip()
    tokens = processed.split() if processed else []
    return {"original": original, "processed": processed, "tokens": tokens}

# ---- Prompt builder ----
def build_prompt(preproc: dict) -> str:
    """
    Creates a clear prompt for the LLM using the processed question.
    """
    prompt = (
        "You are a helpful, concise assistant for an educational Q&A system.\n\n"
        f"User question (original): {preproc['original']}\n"
        f"User question (processed): {preproc['processed']}\n\n"
        "Respond concisely, cite any assumptions if needed, and answer clearly. "
        "If the question requires more context, ask one clarifying question.\n\n"
        "Answer:"
    )
    return prompt

# ---- LLM call (OpenAI ChatCompletion) ----
def ask_llm(prompt: str, model: str = DEFAULT_MODEL, max_tokens: int = 400):
    """
    Sends prompt to OpenAI chat completions and returns text.
    """
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.2,
            n=1,
        )
        reply = resp.choices[0].message.content.strip()
        return reply
    except Exception as e:
        return f"[Error contacting LLM: {e}]"

# ---- CLI loop ----
def main():
    parser = argparse.ArgumentParser(description="LLM Q&A CLI")
    parser.add_argument("--question", "-q", type=str, help="Question to ask (optional). If omitted, you'll be prompted.")
    parser.add_argument("--model", "-m", type=str, default=DEFAULT_MODEL, help="LLM model to use")
    args = parser.parse_args()

    if args.question:
        question = args.question
    else:
        print("Type your question (press Enter to submit). Ctrl+C to quit.")
        try:
            question = input("Question: ")
        except KeyboardInterrupt:
            print("\nGoodbye.")
            sys.exit(0)

    if not question.strip():
        print("Empty question. Exiting.")
        sys.exit(0)

    pre = preprocess(question)
    prompt = build_prompt(pre)

    print("\n--- Processed question ---")
    print(pre["processed"])
    print("\n--- Tokens (sample) ---")
    print(pre["tokens"][:50])
    print("\nSending to LLM...")

    answer = ask_llm(prompt, model=args.model)
    print("\n--- LLM Answer ---")
    print(answer)
    print("\n(End)")

if __name__ == "__main__":
    main()
