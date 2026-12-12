from google import genai
from google.genai import types

client = genai.Client()
MODELS = ["gemini-3.8-flash","gemini-3.5-flash-lite"]

for model in MODELS:
    try:
        resp = client.models.generate_content(
            model = model,
            contents="Explain RAG to a backend engineer in 3 lines.",
            config = types.GenerateContentConfig(temperature=0.2,
                                                thinking_config=types.ThinkingConfig(thinking_level="low"),
                                                ),
        )

        print(f"[answered by {model}]")
        print(resp.text)
        print(resp.usage_metadata)
        break
    except Exception as e:
        print(f"{model} failed: {e.__class__.__name__}, trying next...")