import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

response = client.chat.completions.create(
    model="meta/muse-ember-1.1:free",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(response.choices[0].message.content)
