import json
import random

from faker import Faker
from locust import HttpUser, between, task

fake = Faker("ar")


class VLLMCompletionUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def post_completion(self):
        prompt = fake.text(max_nb_chars=random.randint(150, 200))
        payload = {
            "model": "news-lora",
            "prompt": prompt,
            "max_tokens": 512,
            "temperature": 0.3,
        }
        response = self.client.post("/v1/completions", json=payload)
        if response.status_code == 200:
            text = response.json()["choices"][0]["text"]
            with open("./vllm_tokens.jsonl", "a", encoding="utf-8") as dest:
                dest.write(
                    json.dumps({"prompt": prompt, "response": text}, ensure_ascii=False)
                    + "\n"
                )
