from flask import Flask, render_template, request, jsonify
import os, re
try:
    import openai
except ImportError:
    raise RuntimeError("Install openai with `pip install openai`")

app = Flask(__name__, static_folder="static", template_folder="templates")

openai.api_key = os.getenv("OPENAI_API_KEY")
DEFAULT_MODEL = "gpt-3.5-turbo"

def preprocess(text: str) -> dict:
    original = text.strip()
    lowered = original.lower()
    processed = re.sub(r"[^a-z0-9\s]", "", lowered)
    processed = re.sub(r"\s+", " ", processed).strip()
    tokens = processed.split() if processed else []
    return {"original": original, "processed": processed, "tokens": tokens}

def build_prompt(preproc: dict) -> str:
    prompt = (
        "You are a helpful assistant. Answer concisely.\n\n"
        f"Original: {preproc['original']}\n"
        f"Processed: {preproc['processed']}\n\nAnswer:"
    )
    return prompt

def ask_llm(prompt: str, model: str = DEFAULT_MODEL, max_tokens: int = 400):
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.2,
            n=1
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[Error contacting LLM: {e}]"

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        question = request.form.get("question", "")
        if not question.strip():
            return render_template("index.html",
                                   error="Please type a question.",
                                   question="",
                                   processed="",
                                   answer="")
        pre = preprocess(question)
        prompt = build_prompt(pre)
        answer = ask_llm(prompt)
        return render_template("index.html",
                               question=pre["original"],
                               processed=pre["processed"],
                               tokens=pre["tokens"],
                               answer=answer)
    return render_template("index.html", question="", processed="", tokens=[], answer="")

if __name__ == "__main__":
    # For local dev
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
