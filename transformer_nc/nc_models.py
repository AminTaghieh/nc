"""
nc_models.py  --  a small, readable Transformer classifier.

The SAME class is used for images (Vision Transformer, ViT) and for text.
Only the first step ("embedding": turning the input into a sequence of tokens)
is different.

Notation (used in all comments)
    B : batch size              T : number of tokens in a sequence
    d : token dimension         H : number of attention heads,  dk = d / H
    L : number of blocks (depth) C : number of classes

One block (pre-LayerNorm transformer), for a token matrix X (T x d):
    A   = softmax( LN(X) Wq (LN(X) Wk)^T / sqrt(dk) )      attention matrix, T x T, rows sum to 1
    X  <- X + A LN(X) Wv Wo                                 (1) attention + residual
    Z   = GELU( LN(X) W1 )                                  MLP hidden layer, T x 4d
    X  <- X + Z W2                                          (2) MLP + residual

Classifier (after the last block):
    h      = mean over tokens of LN_final(X)                the "last-layer feature",  d-vector
    logits = W h + b                                        W is C x d
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.Wv = nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)

    def forward(self, X, mask):
        # X    : B x T x d
        # mask : B x T    (1 = real token, 0 = padding; images have no padding)
        B, T, d = X.shape
        H = self.n_heads
        dk = d // H

        # Split the d features into H heads of size dk
        Q = self.Wq(X).reshape(B, T, H, dk).transpose(1, 2)   # B x H x T x dk
        K = self.Wk(X).reshape(B, T, H, dk).transpose(1, 2)   # B x H x T x dk
        V = self.Wv(X).reshape(B, T, H, dk).transpose(1, 2)   # B x H x T x dk

        S = Q @ K.transpose(2, 3) / math.sqrt(dk)              # B x H x T x T   scores
        S = S.masked_fill(mask[:, None, None, :] == 0, float('-inf'))   # never look at padding
        A = torch.softmax(S, dim=-1)                           # B x H x T x T   each row sums to 1

        O = A @ V                                              # B x H x T x dk
        O = O.transpose(1, 2).reshape(B, T, d)                 # glue the heads back together
        return self.Wo(O), A


class Block(nn.Module):
    def __init__(self, d, n_heads, mlp_ratio):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attention(d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_ratio * d)   # W1
        self.fc2 = nn.Linear(mlp_ratio * d, d)   # W2

    def forward(self, X, mask):
        attn_out, A = self.attn(self.ln1(X), mask)
        X = X + attn_out                         # residual connection 1
        Z = F.gelu(self.fc1(self.ln2(X)))        # MLP hidden layer  (B x T x 4d)
        X = X + self.fc2(Z)                      # residual connection 2
        return X, A


class TransformerClassifier(nn.Module):
    def __init__(self, input_type, target_dim, d, depth, n_heads, mlp_ratio, n_tokens,
                 in_channels=3, patch_size=4, vocab_size=None):
        super().__init__()
        self.input_type = input_type      # 'image' or 'text'
        self.target_dim = target_dim      # C   (same attribute name as the starter code)
        self.depth = depth

        if input_type == 'image':
            # A Conv2d with kernel = stride = patch_size is exactly
            # "cut the image into patches and multiply each flattened patch by a matrix".
            self.patch_embed = nn.Conv2d(in_channels, d, kernel_size=patch_size, stride=patch_size)
        else:
            self.token_embed = nn.Embedding(vocab_size, d)   # a lookup table: word id -> d-vector

        self.pos_embed = nn.Parameter(0.02 * torch.randn(1, n_tokens, d))   # learned positions
        self.blocks = nn.ModuleList([Block(d, n_heads, mlp_ratio) for _ in range(depth)])
        self.ln_final = nn.LayerNorm(d)
        self.classifier = nn.Linear(d, target_dim)            # W (C x d) and b (C)

        self.apply(init_weights_transformer)

    def embed(self, x):
        if self.input_type == 'image':
            X = self.patch_embed(x)                 # B x d x 8 x 8      (32 / 4 = 8 patches per side)
            X = X.flatten(2).transpose(1, 2)        # B x 64 x d         64 tokens
            mask = torch.ones(X.shape[0], X.shape[1], device=x.device)
        else:
            X = self.token_embed(x)                 # B x T x d
            mask = (x != 0).float()                 # word id 0 is padding
        T = X.shape[1]
        X = X + self.pos_embed[:, :T, :]
        return X, mask

    def forward(self, x, keep=False):
        # keep=True also returns every intermediate token matrix and attention matrix
        X, mask = self.embed(x)
        cache = {'X': [X], 'A': [], 'mask': mask}   # X[0] = embedding output, X[l] = output of block l

        for block in self.blocks:
            X, A = block(X, mask)
            if keep:
                cache['X'].append(X)
                cache['A'].append(A)

        X = self.ln_final(X)
        m = mask.unsqueeze(-1)                       # B x T x 1
        h = (X * m).sum(dim=1) / m.sum(dim=1)        # B x d   mean over the real tokens
        logits = self.classifier(h)                  # B x C

        if keep:
            cache['h'] = h
            return logits, cache
        return logits


def init_weights_transformer(m):
    # Standard transformer initialisation: small Gaussian weights, zero biases.
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)


# =====================================================================
# Build a model from the 'Model' part of config.yaml
# =====================================================================
def build_model(model_config, data_info):
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model import NetSimpleConv, init_weights     # the advisor's starter CNN (../model.py)

    kind = model_config['model-type'].lower()
    C = model_config['num-classes']

    if kind.startswith('netsimple'):
        model = NetSimpleConv(model_config['input-channels'], C, model_config['hidden-channels'])
        model.apply(lambda m: init_weights(m, init_scale=model_config['init-scale']))
    elif kind == 'vit':
        model = TransformerClassifier('image', C, model_config['dim'], model_config['depth'],
                                      model_config['heads'], model_config['mlp-ratio'],
                                      n_tokens=(32 // model_config['patch-size']) ** 2,
                                      in_channels=model_config['input-channels'],
                                      patch_size=model_config['patch-size'])
    elif kind == 'text-transformer':
        model = TransformerClassifier('text', C, model_config['dim'], model_config['depth'],
                                      model_config['heads'], model_config['mlp-ratio'],
                                      n_tokens=model_config['max-len'],
                                      vocab_size=model_config['vocab-size'])
    else:
        raise Exception('Unrecognized model architecture requested')
    return model
