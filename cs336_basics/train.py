import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.utils.data import DataLoader , Dataset


from transformer import transformer_lm, CosineAnnealingScheduler , AdamW
from transformer import   gradient_clipper, cross_entropy

from tokenizer import Tokenizer


CONTEXT_LENGTH = 256
VOCAB_SIZE = 10000
BATCH_SIZE = 64

class TinyStoriesDataset(Dataset):
    def __init__(self, bin_path:str, block_size : int = CONTEXT_LENGTH):
        self.filepath = bin_path
        self.block_size = block_size
        
        self.dataset = np.memmap(self.filepath, dtype=np.uint16, mode="r")
        
    def __len__(self):
        return int(len(self.dataset) - self.block_size)  # cannot pick beyond the last block_size+1 
    
    def __getitem__(self, idx):
        chunk = self.dataset[idx : idx + self.block_size + 1]
        
        chunk_tensor = torch.from_numpy(chunk.astype(np.int64))
        
        x = chunk_tensor[:-1]
        y= chunk_tensor[1:]
        
        return x,y 
    
    
def prepare_data():
    train_path = "./archive/train.bin"
    val_path = "./archive/validate.bin"
    train_dataset = TinyStoriesDataset(train_path)
    val_dataset = TinyStoriesDataset(val_path)
    tokenizer_path = "./archive/tokenizer.pkl"
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    tok = Tokenizer(tokenizer_path)
    tok.load()
    return train_loader, val_loader
    
    
def train_samples():
    train_path = "./archive/train.bin"
    val_path = "./archive/validate.bin"
    train_dataset = TinyStoriesDataset(train_path)
    val_dataset = TinyStoriesDataset(val_path)
    tokenizer_path = "./archive/tokenizer.pkl"
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    tok = Tokenizer(tokenizer_path)
    tok.load()
    
    # FIX 1: Create the persistent iterators ONCE
    train_iter = iter(train_loader)
    val_iter = iter(val_loader)
    
    # Loop to fetch 5 COMPLETELY DIFFERENT batches
    for step in range(5):
        print(f"\n================ STEP {step} ================")
        
        # Pull the NEXT batch (this moves forward by 64 sliding-windows)
        x_train, y_train = next(train_iter)
        x_val, y_val = next(val_iter) 
             
        x = x_train.tolist()
        y = y_train.tolist()
        
        # FIX 2: Only look at the FIRST story in this batch (index 0).
        # This avoids printing the 63 overlapping sliding-window copies!
        print("--- TRAIN SAMPLE ---")
        print("INPUT X: ", tok.decode(x[0]))
        print("TARGET Y:", tok.decode(y[0]))
        print("-" * 50)
        
        print("--- VALIDATION SAMPLE ---")
        print("INPUT X: ", tok.decode(x_val.tolist()[0]))
        print("TARGET Y:", tok.decode(y_val.tolist()[0]))
        print("-" * 50)
         

def train_loop(dataloader, val_data, model, loss_fn, optimizer, lr_scheduler, device):
    size = len(dataloader.dataset)
    print(f"Size of training set: {size}")
    model.train()
    for batch, (x,y) in enumerate(dataloader):
        x = x.to(device=device, dtype=torch.long)
        y = y.to(device=device, dtype=torch.long)
        
        logits = model(x)
        
        logits_flat = logits.view(-1, logits.size(-1))
        y_flat = y.view(-1)
        
        loss = loss_fn(logits_flat, y_flat)
        
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad() 
        
        
        if batch % 100 == 0:
            loss, current = loss.item(), batch * BATCH_SIZE
            current_lr = lr_scheduler.get_last_lr()[0]
            print(f"Train loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                
                for val_batch, (x,y) in enumerate(val_data):
                    if val_batch>5:
                        break 
                    x = x.to(device=device, dtype=torch.long)
                    y = y.to(device=device, dtype=torch.long)
                    logits = model(x)
                    logits_flat = logits.view(-1, logits.size(-1))
                    y_flat = y.view(-1)
                    val_loss += (loss_fn(logits_flat, y_flat)).item()
                
            print(f"\n--- Validation Loss: {val_loss/5 :>7f} ---\n")
            torch.save(model.state_dict(), "./archive/model.pth")
            model.train()

        
        if batch > 5000:
            break            
                    

    
    
    
                

         
def train(vocab_size=VOCAB_SIZE,d_model=512 , d_ff = 1344, num_heads=16,num_layers=4 ,device=None, dtype=None) :
    
    transformer_model = transformer_lm(vocab_size=vocab_size, 
            num_heads=num_heads, num_layers=num_layers, d_ff=d_ff, d_model=d_model,device=device,dtype=dtype )
    loss_fn = F.cross_entropy
    optimizer = AdamW(transformer_model.parameters())
    lr_scheduler = CosineAnnealingScheduler(optimizer=optimizer, T_w = 1000, T_c=2000)
    
    train_data, val_data = prepare_data()
    train_loop(train_data,val_data, transformer_model, loss_fn, optimizer, lr_scheduler, device)
    
    return transformer_model

@torch.no_grad() # Added parenthesis
def inference(text="Once ", model_path="./archive/model.pth", max_len:int = CONTEXT_LENGTH, tok=None, device="cpu"):
    
    # 1. Initialize the raw architecture
    model = transformer_lm(
        vocab_size=10000, 
        num_heads=16, 
        num_layers=4, 
        d_ff=1344, 
        d_model=512,
        device=device 
    )
    
    # 2. FIXED: Actually load your trained weights into the model!
    # map_location ensures it loads safely whether you are on CPU or GPU
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    
    model = model.to(device=device)
    model.eval()
    
    ids = tok.encode(text)
    end_token_id = 256
    
    print(f"Starting prompt IDs: {ids}")
    
    for _ in range(max_len):
        # 3. Cleaned up tensor creation into a single, efficient line
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        
        # 4. Use autocast to match your training precision and save memory
        # Automatically detects if you are using cuda or cpu
        amp_device = 'cuda' if 'cuda' in str(device) else 'cpu'
        with torch.amp.autocast(amp_device, dtype=torch.bfloat16):
            # 5. FIXED: Removed the invalid 'device' argument
            logits = model(x) 
            
        # Isolate the logits for the very last token
        logits = logits[0, -1, :]
        logits /= 0.8
        probs = F.softmax(logits, dim=-1)
        
        # 3. Roll the dice! Sample 1 token based on those probabilities
        pred = torch.multinomial(probs, num_samples=1).item()
        
        ids.append(pred)
        
        # Stop generating if it predicts the end of the story
        if pred == end_token_id:
            break
    
    answer = tok.decode(ids)
    print("\n--- Generated Story ---")
    print(answer)
        
        
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = train(device=device, dtype=torch.bfloat16)
    
    torch.save(model.state_dict(), "./archive/model.pth")
    
    tok = Tokenizer("./archive/tokenizer")
    text = "Once upon "
    inference(text=text,model=model, max_len=CONTEXT_LENGTH, tok=tok, device=device)
    
    
