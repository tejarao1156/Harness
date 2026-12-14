import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

response = client.chat.completions.create(
    model=os.environ["model"],
    messages=[{"role": "user", "content": "what is your intetelligence ranking?!"}],
)

print(response.choices[0].message.content)
