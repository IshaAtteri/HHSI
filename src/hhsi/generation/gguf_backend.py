from hashlib import sha256
import json
from urllib.request import Request, urlopen


class GGUFBackend:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.properties = self.request("/props")
        self.template = self.properties["chat_template"]
        self.template_fingerprint = sha256(self.template.encode()).hexdigest()

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.url + path, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    def tokenize(self, text, *, special=False):
        return self.request("/tokenize", {
            "content": text, "add_special": False, "parse_special": special,
        })["tokens"]

    def encode_text(self, text):
        return self.tokenize(text)

    def encode_messages(self, messages):
        safe = [{**message, "content": message["content"].replace("<|", r"\u003c|")}
                for message in messages]
        rendered = self.request("/apply-template", {"messages": safe})
        return self.tokenize(rendered["prompt"], special=True)

    def generate(self, input_ids, *, max_new_tokens, decoding):
        if decoding != {"temperature": 0, "seed": 42}:
            raise ValueError("Expected the frozen greedy decoding configuration")
        result = self.request("/completion", {
            "prompt": list(input_ids), "n_predict": max_new_tokens,
            "temperature": 0, "seed": 42, "cache_prompt": False,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        })
        self.last_execution = {
            "timings": result["timings"], "stop_type": result.get("stop_type"),
            "truncated": result.get("truncated"),
        }
        if self.last_execution["truncated"]:
            raise RuntimeError("llama.cpp truncated the frozen input")
        return result["content"], result["tokens_predicted"]
