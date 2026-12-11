from openai import OpenAI
import os

from dotenv import load_dotenv

load_dotenv()

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["GATEWAY_API_KEY"])

response = client.chat.completions.create(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": "Say hi in 5 words"}],
)

print(response.choices[0].message.content)
print(response.usage)
