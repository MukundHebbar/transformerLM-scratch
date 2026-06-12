import os
import regex as re 
import multiprocessing as mp
import pickle
import argparse
import numpy as np
from pretokenization_example import find_chunk_boundaries
from collections import Counter
from typing import BinaryIO
from tqdm import tqdm

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    """ 
    The tokenizer class implements a BPE tokenizer that upon training prepares a vocabulary
    and a list of merges. 
    """
    def __init__(self, file_path): # file path is to save the tokenizer dict and vocabulary
        self.vocab = {}
        self.merges = []
        self.vocab_size = 0
        self.num_merges=0
        self.merges_rank={}
        self.filepath = file_path
        self.cache_dict = {}
    
    def save(self):
        voc = self.vocab
        m = self.merges
        r =self.merges_rank
        with open(self.filepath , "wb") as f:
            pickle.dump( { 
                "vocab":voc,
                "merges":m, 
                "merges_rank":r,
                "inv_vocab":self.inv_vocab
            }, f) 
        print(f"Tokenizer saved to {self.filepath}")    

    def load(self):
        with open(self.filepath, "rb") as f:
            data = pickle.load(f)
            self.vocab = data["vocab"]
            self.merges = data["merges"]
            self.merges_rank = data["merges_rank"]
            self.inv_vocab = data["inv_vocab"]

        print(f"Trained BPE tokenizer loaded from {self.filepath}")       

    
    def train_bpe(self, input_path : str, vocab_size : int, special_tokens : list[str]):
        split_token = "<|endoftext|>"
        pretokenized = parallel_pretokenize(input_path , 6, split_token , 5) 
        print("pretokenization done")
        
        for i in range(256):
            self.vocab[i] = bytes([i])

        curr = 256   

        for token in special_tokens:
            self.vocab[curr] = token.encode("utf-8", errors="ignore")  
            curr += 1

        # merge step begins now  
        self.vocab_size = vocab_size

        self.num_merges =  self.vocab_size - len(self.vocab)

        pair_counts = Counter()
        for key, value in pretokenized.items():
            l = len(key)
            for ch in range(l-1):
                pair_counts[(key[ch], key[ch+1])] += value

        # 2. START THE MERGE LOOP
        for _ in  tqdm(range(self.num_merges), desc="Training the BPE"):
            
            # Safety break if we run out of pairs
            if not pair_counts:
                break
                
            # Get the best pair
            best_pair = max(pair_counts.keys(), key=lambda p: (pair_counts[p], p))

            self.merges.append(best_pair)
            merged_bytes = best_pair[0] + best_pair[1]
            self.vocab[curr] = merged_bytes 
            curr += 1

            

            for word_tuple, count in list(pretokenized.items()):
                if len(word_tuple) < 2:
                    continue
                elif best_pair[0] not in word_tuple:
                    continue 

                new_tuple = []
                idx = 0
                merge_happened = False
                
                while idx < len(word_tuple):
                    if idx < len(word_tuple) - 1 and word_tuple[idx] == best_pair[0] and word_tuple[idx+1] == best_pair[1]:
                        new_tuple.append(merged_bytes)
                        idx += 2
                        merge_happened = True
                    else:
                        new_tuple.append(word_tuple[idx])
                        idx += 1
                        

                # 3. THE OPTIMIZATION: INCREMENTALLY UPDATE THE CACHE
                if merge_happened:
                    new_tuple_t = tuple(new_tuple)
                    pretokenized[new_tuple_t] += count
                    # delete the old word
                    del  pretokenized[word_tuple]
                    
                    # Subtract all the original pairs of this word from the cache
                    for i in range(len(word_tuple) - 1):
                        old_pair = (word_tuple[i], word_tuple[i+1])
                        pair_counts[old_pair] -= count
                        if pair_counts[old_pair] <= 0:
                            del pair_counts[old_pair] # Keep dictionary small and fast
                    
                    # Add all the new pairs formed by the merged word to the cache
                    for i in range(len(new_tuple_t) - 1):
                        new_pair = (new_tuple_t[i], new_tuple_t[i+1])
                        pair_counts[new_pair] += count

        
        self.merges_rank = {pair: i for i, pair in enumerate(self.merges)}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
        self.save()        
            
    def encode(self, text: str , split_token : str = "<|endoftext|>"):
        

        merges_rank = self.merges_rank
        inv_vocab = self.inv_vocab
        split_text = text.split(split_token) 
        split_token_id = inv_vocab[split_token.encode("utf-8", errors="ignore")]
        ids = [] 
        
        cache_dict = self.cache_dict
        
        for idx, text_block in enumerate(split_text):
            words = re.findall(PAT, text_block)
            for word in words:
            # 3. Convert word into a list of 1-byte sequences
                
                if word in cache_dict:
                    ids.extend(cache_dict[word])
                    continue 
                
                word_tokens = [bytes([b]) for b in word.encode("utf-8")]
            
                # 4. The Merge Engine
                while len(word_tokens) >= 2:
                # Find the pair in this word that has the LOWEST rank (was merged earliest in training)
                    best_pair = None
                    best_rank = float('inf')
                
                # Scan the word for adjacent pairs
                    for i in range(len(word_tokens) - 1):
                        pair = (word_tokens[i], word_tokens[i+1])
                        if pair in merges_rank and merges_rank[pair] < best_rank:
                            best_pair = pair
                            best_rank = merges_rank[pair]
                
                # If no pairs in this word exist in our merge list, we are done merging this word!
                    if best_pair is None:
                        break
                
                    # 5. Execute the merge for the best_pair
                    # We do this identically to the training loop to avoid overlapping bugs
                    new_tokens = []
                    i = 0
                    while i < len(word_tokens):
                        if i < len(word_tokens) - 1 and word_tokens[i] == best_pair[0] and word_tokens[i+1] == best_pair[1]:
                        # Combine them!
                            new_tokens.append(best_pair[0] + best_pair[1])
                            i += 2 # Skip the next token since it was absorbed
                        else:
                            new_tokens.append(word_tokens[i])
                            i += 1
                        
                    word_tokens = new_tokens
            
                # 6. Convert the final merged byte-tokens into their Integer IDs
                cache_dict[word] = []
                for token in word_tokens:
                    # Using .get() just in case an alien byte appears, though it shouldn't happen
                    if token in inv_vocab:
                        ids.append(inv_vocab[token])
                        (cache_dict[word]).append(inv_vocab[token])
            
            if idx < len(split_text)-1:
                ids.append(split_token_id)
            
                    
        return ids

        
    def decode(self, ids: list[int]):
        vocab = self.vocab
        byte_chunks = []

        for id in ids:
            if id in vocab:
                token_byte = vocab[id]
                byte_chunks.append(token_byte)

            else:
                print("Warning token not found")


        all_bytes = b"".join(byte_chunks)
        text = all_bytes.decode("utf-8", errors="replace")

        return text            

    def make_dataset(self, input_path , bin_path : str, chunk_size=4096*4):
        
        buffer = []
        
        with open(bin_path,"wb") as wf:
            with open(input_path, "r", encoding="utf-8") as rf:
                
                for line in tqdm(rf, desc="tokenizing file"):
                    buffer.append(line)
                    
                    if len(buffer) == chunk_size:
                        text_chunk = "".join(buffer)
                        ids = self.encode(text_chunk)
                        np_ids = np.array(ids, dtype=np.uint16)
                        wf.write(np_ids.tobytes())
                        buffer = []
                
                if buffer:
                    text_chunk = "".join(buffer)
                    ids = self.encode(text_chunk)
                    np_ids = np.array(ids, dtype=np.uint16)
                    wf.write(np_ids.tobytes())
                    buffer = []  
                        
        print(f"Successfuly wrote the dataset to {bin_path}")    
                

        



def parallel_pretokenize( input_path: str , desired_num_chunks : int, split_special_token: bytes, num_processes : int):
        with open(input_path, "rb") as f:
            split_token_binary = split_special_token.encode("utf-8")
            boundaries = find_chunk_boundaries(f, desired_num_chunks, split_special_token=split_token_binary)
            tasks = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            tasks.append((input_path, split_special_token,start, end))

        total_counts = Counter()

        with mp.Pool(processes=num_processes) as pool:
            results = pool.map(process_chunk , tasks)

            for chunk_obtained in results:
                total_counts.update(chunk_obtained)

        return total_counts        



def process_chunk(args):
    
    file_path, special_token_str, start ,end  = args
    chunk_counter= Counter()

    with open(file_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end-start)
        chunk_text = chunk.decode("utf-8", errors="ignore")
        special_token_str = special_token_str
        documents = chunk_text.split(special_token_str) 

        for doc in documents:
            for match in re.finditer(PAT, doc):
                word = match.group()
                word_bytes = tuple( bytes([b]) for b in  word.encode("utf-8"))
                chunk_counter[word_bytes] += 1    
                
        return chunk_counter
    
if __name__ == "__main__":
    # 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="Train or Load a BPE Tokenizer")
    
    # Add a mutually exclusive group so the user must pick EXACTLY one action
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true", help="Train a new tokenizer from scratch")
    group.add_argument("--load", action="store_true", help="Load an existing pre-trained tokenizer")
    group.add_argument("--make", action="store_true", help="Tokenize the dataset and save to a bin file")
    # Parse the arguments from the command line
    args = parser.parse_args()

    # Paths configuration
    stories_train_path = "./archive/train.txt"
    stories_val_path = "./archive/validation.txt"
    tokenizer_path = "./archive/tokenizer.pkl" # Added .pkl extension for clarity
    train_path = "./archive/train.bin"
    val_path="./archive/validate.bin"
    
    tok = Tokenizer(tokenizer_path)  # Keep instantiation clean
    
    # 2. Handle the flags
    if args.train:
        print(f"Starting training pipeline using source file: {stories_train_path}...")
        tok.train_bpe(stories_train_path, 10000, ["<|endoftext|>"])
        
    elif args.load:
        if not os.path.exists(tokenizer_path):
            print(f"Error: Cannot load tokenizer. File not found at {tokenizer_path}")
            exit(1)
            
        print(f"Loading tokenizer state from {tokenizer_path}...")
        tok.load()
        sample_text = "The squirrel woke up at noon <|endoftext|> and ate some jam. This is end of text <|endoftext|>"

        ids = tok.encode(sample_text)

        print("encoded ",ids)

        decoded = tok.decode(ids)
        print(f"The decoded string {decoded}")
    
    elif args.make:
        tok.load()
        tok.make_dataset(stories_train_path, train_path)
        tok.make_dataset(stories_val_path, val_path)
        print("Successfully saved stories train and val into tokenized bin files")
        

