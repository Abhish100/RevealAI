import re
import os
import json
from bs4 import BeautifulSoup
from pathlib import Path

def clean_html(text):
    s = BeautifulSoup(text, "html.parser")
    return re.sub(r'\s+', ' ', s.get_text()).strip()

def preprocess_liar():
    raw_dir = Path("data/raw/liar")
    processed_dir = Path("data/processed/text")
    processed_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation", "test"]:
        in_path = raw_dir / f"{split}.json"
        out_path = processed_dir / f"{split}.jsonl"
        if not in_path.exists():
            continue
        with open(in_path) as f:
            data = json.load(f)
        with open(out_path, "w") as out_f:
            for item in data:
                text = clean_html(item.get("text", ""))
                label = item.get("label", 0)
                out_f.write(json.dumps({"text": text, "label": label}) + "\n")

if __name__ == "__main__":
    preprocess_liar()
