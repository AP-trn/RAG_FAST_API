import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

client = InferenceClient(
    token=os.getenv("HF_TOKEN")
)

response = client.chat.completions.create(
    model=os.getenv("HF_MODEL"),
    messages=[
        {
            "role": "user",
            "content": "What is Retrieval Augmented Generation?"
        }
    ],
    max_tokens=100
)

print(response.choices[0].message.content)