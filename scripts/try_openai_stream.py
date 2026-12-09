from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed-yet")

stream = client.chat.completions.create(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": "Count from one to ten in words"}],
    stream=True,
)

for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()