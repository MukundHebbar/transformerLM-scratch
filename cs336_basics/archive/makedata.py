from datasets import load_dataset

ds = load_dataset("roneneldan/TinyStories", split="train")

num_stories = len(ds)
stories_per_chunk = num_stories // 6

filename = "train.txt"

with open(filename , "w", encoding="utf-8") as f:
    for i, row in enumerate(ds):
        f.write(row["text"])
        f.write("<|endoftext|>\n")

        