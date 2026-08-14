import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random

# ============================================================================
# DATASET
# ============================================================================
class ArithmeticDataset(Dataset):
    """
    Simple dataset for arithmetic: "1 + 1 = 2", "2 + 2 = 4"
    Tokenizes into: [num1, +, num2, =, result]
    """
    def __init__(self, examples):
        self.examples = examples
        # Simple vocab: 0=PAD, 1=+, 2=-, 3==, 4=EOS, 5+=<start>, 6-9=numbers 1-4
        self.vocab = {
            '<pad>': 0,
            '+': 1,
            '-': 2,
            '=': 3,
            '<eos>': 4,
            '<start>': 5,
            '1': 6,
            '2': 7,
            '3': 8,
            '4': 9,
        }
        self.vocab_size = len(self.vocab)
        self.seq_len = 512  # Support longer sequences (up to 512 tokens)
    
    def tokenize(self, example):
        """Convert "1 + 1 = 2" to token ids"""
        tokens = [self.vocab['<start>']]
        tokens.extend([self.vocab[t] for t in example.split()])
        tokens.append(self.vocab['<eos>'])
        
        # Pad to fixed length
        while len(tokens) < self.seq_len:
            tokens.append(self.vocab['<pad>'])
        
        return tokens[:self.seq_len]
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        tokens = self.tokenize(example)
        
        # Input: all but last token, Target: all but first token
        input_seq = torch.tensor(tokens[:-1], dtype=torch.long)
        target_seq = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_seq, target_seq


# ============================================================================
# MODEL: Barebone Transformer
# ============================================================================
class BareboneLLM(nn.Module):
    """
    Minimal LLM with:
    - Token embedding
    - Single transformer block (1 layer)
    - Simple attention
    - Output linear layer
    """
    def __init__(self, vocab_size, d_model=280, seq_len=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        
        # Positional encoding (learnable)
        self.pos_embedding = nn.Embedding(seq_len, d_model)
        
        # Single transformer block (beefed up for 1M params)
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,  # 4 attention heads
            dim_feedforward=1100,  # Larger FFN
            dropout=0.1,
            batch_first=True,
            activation='relu'
        )
        
        # Output layer: predict next token
        self.output_linear = nn.Linear(d_model, vocab_size)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        batch_size, seq_len = x.shape
        
        # Token embedding
        x_emb = self.embedding(x)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(positions)
        x_emb = x_emb + pos_emb
        
        # Transformer encoding
        x_transformed = self.transformer_layer(x_emb)  # (batch_size, seq_len, d_model)
        
        # Output logits
        logits = self.output_linear(x_transformed)  # (batch_size, seq_len, vocab_size)
        
        return logits


# ============================================================================
# TRAINING LOOP
# ============================================================================
def train_model(model, train_loader, num_epochs=500, learning_rate=0.01, device='cpu'):
    """Train the model"""
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding token
    
    print("Starting training...")
    for epoch in range(num_epochs):
        total_loss = 0
        for input_seq, target_seq in train_loader:
            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)
            
            # Forward pass
            logits = model(input_seq)  # (batch_size, seq_len, vocab_size)
            
            # Compute loss
            # Reshape for loss computation
            loss = criterion(
                logits.reshape(-1, model.vocab_size),
                target_seq.reshape(-1)
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 100 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f}")
    
    print("Training complete!")
    return model


# ============================================================================
# INFERENCE
# ============================================================================
def generate(model, prompt_tokens, vocab_inv, max_len=20, device='cpu', seq_len=512):
    """Generate text token by token"""
    model.eval()
    model.to(device)
    
    generated = prompt_tokens.copy()
    
    with torch.no_grad():
        for _ in range(max_len):
            # Pad to sequence length
            seq = generated + [0] * (seq_len - len(generated))
            seq = seq[:seq_len]
            
            input_tensor = torch.tensor([seq], dtype=torch.long, device=device)
            logits = model(input_tensor)
            
            # Get logits at position just after last real token
            last_pos = min(len(generated) - 1, seq_len - 1)
            last_logits = logits[0, last_pos, :]
            next_token = last_logits.argmax(dim=-1).item()
            
            generated.append(next_token)
            
            # Stop at EOS token (id=4)
            if next_token == 4:
                break
    
    return generated


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    # Set seed for reproducibility
    torch.manual_seed(42)
    random.seed(42)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Create dataset with simple examples
    examples = [
        "1 + 1 = 2",
        "2 + 2 = 4",
    ]
    
    dataset = ArithmeticDataset(examples)
    print("Dataset examples:")
    for ex in examples:
        tokens = dataset.tokenize(ex)
        print(f"  '{ex}' -> {tokens}")
    print()
    
    # Create data loader
    train_loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    # Initialize model (now with ~1M parameters)
    model = BareboneLLM(
        vocab_size=dataset.vocab_size,
        d_model=280,
        seq_len=512
    )
    print(f"Model vocab size: {dataset.vocab_size}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}\n")
    
    # Train (more epochs for larger model)
    model = train_model(model, train_loader, num_epochs=1000, learning_rate=0.001, device=device)
    
    # Inference
    print("\n" + "="*50)
    print("INFERENCE")
    print("="*50)
    
    # Create inverse vocabulary
    vocab_inv = {v: k for k, v in dataset.vocab.items()}
    
    # Test: generate "1 + 1 ="
    print("\nPrompt: '1 + 1 ='")
    prompt = [dataset.vocab['<start>'], dataset.vocab['1'], dataset.vocab['+'], dataset.vocab['1'], dataset.vocab['=']]
    generated = generate(model, prompt, vocab_inv, device=device, seq_len=dataset.seq_len)
    
    output = ' '.join([vocab_inv.get(t, '?') for t in generated if t != dataset.vocab['<pad>']])
    print(f"Generated: {output}")
    
    # Test: generate "2 + 2 ="
    print("\nPrompt: '2 + 2 ='")
    prompt = [dataset.vocab['<start>'], dataset.vocab['2'], dataset.vocab['+'], dataset.vocab['2'], dataset.vocab['=']]
    generated = generate(model, prompt, vocab_inv, device=device, seq_len=dataset.seq_len)
    
    output = ' '.join([vocab_inv.get(t, '?') for t in generated if t != dataset.vocab['<pad>']])
    print(f"Generated: {output}")
