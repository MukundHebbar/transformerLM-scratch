# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

My Implementation of major parts of the assignment.
The training code for both the model and the BPE tokenizer is present in the folder cs336_basics  

From scratch Implementation and training of BPE tokenizer, decoder autoregressive transformer model with multi head self attention modules and RoPE embeddings for positional encoding using pytorch. 
Training tokenized and processing the dataset using multiprocessing module for faster processing
Implementation of AdamW, Cosine annealing LR rate scheduler and gradient clipping, from scrath using tensor manipulations.
Dataset - TinyStories dataset. 
Trained using the dataset  

## Setup

### Use Package Manager: uv
1. Create env using : uv venv , and then run uv sync --no_install flash_attn , uv sync
2. run makedata.py from archive to load the dataset and save in form of csv files.
3. run tokenizer.py with args --train for training and saving the BPE tokenizer, --load for a simple test and --make to tokenize the dataset. 
4. train.py to train and save the model



