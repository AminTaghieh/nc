"""
nc_data.py  --  load the datasets as tensors.

Every dataset fits in memory, so no DataLoader is used. Each dataset is returned as
    X : the inputs  (a big tensor, one row per sample)
    Y : the labels  (a vector of integers 0..C-1)
and a mini-batch is simply   X[idx], Y[idx]   for a vector of indices idx.

Datasets
    CIFAR-10 : 50,000 train / 10,000 test colour images, 32 x 32, C = 10 classes
    AG News  : 120,000 train / 7,600 test news headlines,      C = 4  classes
"""
import os
import re
import csv
import numpy as np
import torch


# =====================================================================
# CIFAR-10
# =====================================================================
def read_cifar_binary(file_list):
    # The binary CIFAR-10 format: each image is 3073 bytes
    #     byte 0       : label (0..9)
    #     bytes 1..3072: pixels, 1024 red, then 1024 green, then 1024 blue (32 x 32 each)
    X_parts = []
    Y_parts = []
    for file_name in file_list:
        raw = np.fromfile(file_name, dtype=np.uint8)
        raw = raw.reshape(-1, 3073)                       # (images) x 3073
        Y_parts.append(raw[:, 0])
        X_parts.append(raw[:, 1:].reshape(-1, 3, 32, 32))  # (images) x 3 x 32 x 32
    X = torch.tensor(np.concatenate(X_parts), dtype=torch.float32) / 255.0   # pixel values in [0, 1]
    Y = torch.tensor(np.concatenate(Y_parts), dtype=torch.long)
    return X, Y


def load_cifar10(data_root):
    folder = os.path.join(data_root, 'cifar10', 'cifar-10-batches-bin')
    train_files = [os.path.join(folder, 'data_batch_%d.bin' % i) for i in range(1, 6)]
    test_files = [os.path.join(folder, 'test_batch.bin')]

    Xtr, Ytr = read_cifar_binary(train_files)   # 50000 x 3 x 32 x 32
    Xte, Yte = read_cifar_binary(test_files)    # 10000 x 3 x 32 x 32

    # Normalise every colour channel:  x <- (x - mean) / std   (statistics of the TRAIN set)
    mean = Xtr.mean(dim=(0, 2, 3), keepdim=True)   # 1 x 3 x 1 x 1
    std = Xtr.std(dim=(0, 2, 3), keepdim=True)     # 1 x 3 x 1 x 1
    Xtr = (Xtr - mean) / std
    Xte = (Xte - mean) / std

    info = {'num_classes': 10,
            'class_names': ['airplane', 'automobile', 'bird', 'cat', 'deer',
                            'dog', 'frog', 'horse', 'ship', 'truck']}
    return Xtr, Ytr, Xte, Yte, info


# =====================================================================
# AG News (text)
# =====================================================================
def tokenize(text):
    # very simple word tokenizer: lower case, keep only letters / digits / apostrophes
    text = text.lower().replace('\\', ' ')
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def read_agnews_csv(file_name):
    texts = []
    labels = []
    with open(file_name, 'r', encoding='utf-8') as f:
        for row in csv.reader(f):
            # row = [label (1..4), title, description]
            labels.append(int(row[0]) - 1)          # make labels 0..3
            texts.append(row[1] + ' ' + row[2])     # title + description
    return texts, labels


def words_to_matrix(word_lists, vocab, max_len):
    # Turn a list of word lists into an integer matrix  N x max_len.
    # 0 = <pad> (empty position),  1 = <unk> (word not in vocabulary)
    N = len(word_lists)
    X = torch.zeros(N, max_len, dtype=torch.long)
    for n in range(N):
        ids = [vocab.get(w, 1) for w in word_lists[n][:max_len]]
        if len(ids) == 0:
            ids = [1]                      # never allow an empty sequence
        X[n, :len(ids)] = torch.tensor(ids)
    return X


def load_agnews(data_root, max_len=64, vocab_size=20000):
    folder = os.path.join(data_root, 'ag_news')
    texts_tr, Ytr = read_agnews_csv(os.path.join(folder, 'train.csv'))
    texts_te, Yte = read_agnews_csv(os.path.join(folder, 'test.csv'))

    words_tr = [tokenize(t) for t in texts_tr]
    words_te = [tokenize(t) for t in texts_te]

    # Vocabulary = the (vocab_size - 2) most frequent words of the TRAIN set
    counts = {}
    for words in words_tr:
        for w in words:
            counts[w] = counts.get(w, 0) + 1
    most_frequent = sorted(counts, key=counts.get, reverse=True)[:vocab_size - 2]
    vocab = {'<pad>': 0, '<unk>': 1}
    for w in most_frequent:
        vocab[w] = len(vocab)

    Xtr = words_to_matrix(words_tr, vocab, max_len)   # 120000 x max_len
    Xte = words_to_matrix(words_te, vocab, max_len)   #   7600 x max_len
    Ytr = torch.tensor(Ytr, dtype=torch.long)
    Yte = torch.tensor(Yte, dtype=torch.long)

    lengths = np.array([len(w) for w in words_tr])
    info = {'num_classes': 4,
            'class_names': ['World', 'Sports', 'Business', 'Sci/Tech'],
            'vocab': vocab,
            'mean_length': float(lengths.mean()),
            'frac_truncated': float((lengths > max_len).mean())}
    return Xtr, Ytr, Xte, Yte, info


# =====================================================================
# One entry point used by train.py and measure.py
# =====================================================================
def load_dataset(data_config):
    data_root = data_config['data-root']
    name = data_config['dataset-id'].lower()
    if name == 'cifar10':
        return load_cifar10(data_root)
    elif name == 'agnews':
        return load_agnews(data_root, data_config['max-len'], data_config['vocab-size'])
    else:
        raise Exception('Unknown dataset ' + name)


def balanced_subset(Y, per_class, seed=0):
    # indices of the first `per_class` samples of every class (after a fixed shuffle)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(Y), generator=g)
    idx = []
    for c in range(int(Y.max()) + 1):
        idx_c = perm[Y[perm] == c][:per_class]
        idx.append(idx_c)
    return torch.sort(torch.cat(idx)).values
