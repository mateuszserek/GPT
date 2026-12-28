import torch
import torch.nn as nn
from torch.nn import functional as F
import math


class Head(nn.Module):
    def __init__(self, n_embd, head_size, dropout):
        super().__init__()

        self.query = nn.Linear(n_embd, head_size)
        self.key = nn.Linear(n_embd, head_size)
        self.value = nn.Linear(n_embd, head_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x) 
        v = self.value(x) 

        attention = q @ k.transpose(-2, -1)
        attention = attention * 1 / math.sqrt(k.size(-1))

        T = x.size(1)

        mask = torch.tril(
            torch.ones(T, T, device=x.device)
        )

        attention = attention.masked_fill(mask == 0, float('-inf'))
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)
        return attention @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, n_embd, dropout):
        super().__init__()
        
        self.head_size = n_embd // n_heads
        self.heads = nn.ModuleList([Head(n_embd, self.head_size, dropout) for _ in range(n_heads)])
        self.proj = nn.Linear(n_heads * self.head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        results = [head(x) for head in self.heads]
        y = torch.cat(results, dim=-1)
        return self.dropout(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd, n_heads, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

        self.attention = MultiHeadAttention(n_heads, n_embd, dropout)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x 

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_heads, n_layers, dropout):
        """
        vocab_size: ammount of unique tokens in the vocabulary
        block_size: maximum length of the input sequence
        n_embd: size of the embedding vector
        n_heads: number of attention heads
        n_layers: number of transformer blocks
        dropout: dropout rate for regularization
        """
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.block_args = (n_embd, n_heads, dropout)
        self.GPTBlocks = nn.Sequential(*[Block(*self.block_args) for _ in range(n_layers)])
        self.deembedding = nn.Linear(n_embd, vocab_size)
        self.ln = nn.LayerNorm(n_embd)

        self.deembedding.weight = self.token_embedding.weight

    def forward(self, x, y=None):
        loss = None
        token_emb = self.token_embedding(x) 
        pos_emb = self.position_embedding(torch.arange(x.size(1), device=x.device))
        x = token_emb + pos_emb
        x = self.GPTBlocks(x)
        x = self.ln(x)
        logits = self.deembedding(x)
        if y is not None:
            B, T, C = logits.shape
            logits_loss = logits.view(B*T, C)
            y = y.view(B*T)
            loss = F.cross_entropy(logits_loss, y)

        return logits, loss