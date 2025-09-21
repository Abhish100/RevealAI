import argparse
import yaml
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, AutoTokenizer
from datasets import load_from_disk
import torch


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    config = load_config(args.config)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=config["num_labels"])

    ds = load_from_disk("data/processed/text")
    def tokenize_fn(x):
        return tokenizer(x["text"], truncation=True, padding="max_length", max_length=config["max_length"])
    ds = ds.map(tokenize_fn, batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    args_tr = TrainingArguments(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["batch_size"],
        num_train_epochs=config["epochs"],
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available()
    )
    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"] if "validation" in ds else None
    )
    trainer.train()
    trainer.save_model(config["output_dir"])

if __name__ == "__main__":
    main()
