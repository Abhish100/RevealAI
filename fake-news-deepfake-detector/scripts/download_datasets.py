from datasets import load_dataset

ds = load_dataset("liar")  # example, can be replaced with other datasets

ds.save_to_disk("data/raw/liar")
