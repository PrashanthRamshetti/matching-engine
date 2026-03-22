"""
Downloads all-MiniLM-L6-v2 directly via requests (bypasses huggingface_hub SSL issues).
Places files in the correct HuggingFace cache folder so sentence-transformers finds them.
"""
import os, ssl, pathlib, shutil
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
ssl._create_default_https_context = ssl._create_unverified_context

import requests
requests.packages.urllib3.disable_warnings()

BASE_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
CACHE_DIR = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / "8613b19f8d65a3eb5fddcd3cb26b41e67c06e35a"

FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
    "special_tokens_map.json",
    "modules.json",
    "sentence_bert_config.json",
    "pytorch_model.bin",
    "1_Pooling/config.json",
]

def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  Already exists: {dest.name}")
        return
    print(f"  Downloading {dest.name} ...", end=" ", flush=True)
    r = requests.get(url, verify=False, stream=True, timeout=120)
    r.raise_for_status()
    with open(dest, "wb") as f:
        shutil.copyfileobj(r.raw, f)
    print(f"OK ({dest.stat().st_size // 1024}KB)")

print(f"Saving to: {CACHE_DIR}\n")
for fname in FILES:
    download(f"{BASE_URL}/{fname}", CACHE_DIR / fname)

print("\nDone! Testing model load...")
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded successfully!")
