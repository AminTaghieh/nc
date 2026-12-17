"""
make_data_figures.py  --  pictures of the data, the learning-rate schedule and the training curves:

    python make_data_figures.py

Writes into figures/:
    data_cifar_samples.pdf    two training images of every CIFAR-10 class
    data_cifar_patches.pdf    one image -> 8 x 8 grid of 4 x 4 patches -> 64 tokens
    data_agnews_lengths.pdf   number of words per AG News text (cut at 64)
    agnews_examples.tex       one example text per class and its first word ids (LaTeX table)
"""
# %% 1. Imports
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nc_data import read_cifar_binary, read_agnews_csv, tokenize, load_agnews
from make_figures import BLUE, ORANGE, INK2, save

DATA = os.path.join('..', 'data')     # folder with cifar10/ and ag_news/ (same as data-root in the configs)
OUT = 'figures'
CIFAR_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
AG_NAMES = ['World', 'Sports', 'Business', 'Sci/Tech']

# %% 2. CIFAR-10: two images per class
folder = os.path.join(DATA, 'cifar10', 'cifar-10-batches-bin')
X, Y = read_cifar_binary([os.path.join(folder, 'data_batch_1.bin')])   # 10000 x 3 x 32 x 32, values in [0, 1]
fig, ax = plt.subplots(2, 10, figsize=(13, 3.2))
for c in range(10):
    idx = np.where(Y.numpy() == c)[0][:2]
    for r in range(2):
        a = ax[r, c]
        a.imshow(X[idx[r]].permute(1, 2, 0).numpy(), interpolation='nearest')
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        if r == 0:
            a.set_title(CIFAR_NAMES[c], fontsize=11)
fig.tight_layout()
save(fig, OUT, 'data_cifar_samples')

# %% 3. CIFAR-10: one image -> 64 patches = 64 tokens
img = X[np.where(Y.numpy() == 7)[0][0]].permute(1, 2, 0).numpy()      # a horse, 32 x 32 x 3
fig = plt.figure(figsize=(13, 3.6))
a1 = fig.add_axes([0.01, 0.08, 0.22, 0.84])
a1.imshow(img, interpolation='nearest'); a1.set_title('32 x 32 image', fontsize=11)
for k in range(1, 8):                              # the 8 x 8 grid of 4 x 4 patches
    a1.axhline(4 * k - 0.5, color='white', lw=1); a1.axvline(4 * k - 0.5, color='white', lw=1)
a1.set_xticks([]); a1.set_yticks([]); a1.grid(False)
a2 = fig.add_axes([0.27, 0.08, 0.72, 0.84])
a2.set_xlim(-0.5, 32 * 5.2); a2.set_ylim(-3, 12.5); a2.set_aspect('equal'); a2.axis('off')
a2.set_title('the same image as a sequence of 64 tokens (row by row); each token = 4 x 4 x 3 = 48 numbers',
             fontsize=11)
for t in range(64):
    i, j = t // 8, t % 8
    patch = img[4 * i:4 * i + 4, 4 * j:4 * j + 4]
    col, row = t % 32, t // 32
    x0, y0 = col * 5.2, (1 - row) * 7.5
    a2.imshow(patch, extent=[x0, x0 + 4, y0, y0 + 4], interpolation='nearest')
    if t % 8 == 0:
        a2.text(x0 + 2, y0 - 1.8, str(t + 1), ha='center', fontsize=8, color=INK2)
save(fig, OUT, 'data_cifar_patches')

# %% 4. AG News: lengths and one example per class
texts, labels = read_agnews_csv(os.path.join(DATA, 'ag_news', 'train.csv'))
lengths = np.array([len(tokenize(t)) for t in texts])
fig, ax = plt.subplots(1, 1, figsize=(7, 3))
ax.hist(lengths, bins=np.arange(0, 180, 4), color=BLUE, edgecolor='white')
ax.axvline(64, color=ORANGE, lw=2)
ax.text(66, ax.get_ylim()[1] * 0.85, 'cut at T = 64\n(%.1f%% of texts are longer)' % (100 * (lengths > 64).mean()),
        color=ORANGE, fontsize=10)
ax.set_xlabel('number of words (title + description)'); ax.set_ylabel('number of texts')
ax.set_title('AG News training set: mean %.1f words, median %d' % (lengths.mean(), np.median(lengths)), fontsize=11)
fig.tight_layout()
save(fig, OUT, 'data_agnews_lengths')

Xtr, Ytr, Xte, Yte, info = load_agnews(DATA)
vocab = info['vocab']


def latex_escape(s):
    for a, b in [('\\', ' '), ('&', '\\&'), ('%', '\\%'), ('$', '\\$'), ('#', '\\#'), ('_', '\\_'),
                 ('{', '\\{'), ('}', '\\}'), ('~', ' '), ('^', ' ')]:
        s = s.replace(a, b)
    return s


lines = [r'\begin{tabular}{@{}lp{7.6cm}p{5.2cm}@{}}', r'\toprule',
         r'class & text (title + description, shortened) & first 8 tokens $\to$ word ids\\\midrule']
for c in range(4):
    n = labels.index(c)
    words = tokenize(texts[n])[:8]
    ids = [vocab.get(w, 1) for w in words]
    short = texts[n] if len(texts[n]) < 150 else texts[n][:147] + '...'
    pairs = ', '.join('%s$\\to$%d' % (latex_escape(w), i) for w, i in zip(words, ids))
    lines.append('%s & %s & \\scriptsize %s\\\\' % (AG_NAMES[c], latex_escape(short), pairs))
lines += [r'\bottomrule', r'\end{tabular}']
with open(os.path.join(OUT, 'agnews_examples.tex'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
# %% 4b. Training curves of all six runs (accuracy per epoch)
RUN_TITLES = [('vit_cifar10', 'ViT, CIFAR-10, wd 0.1, CE'), ('vit_cifar10_wd0', 'ViT, no weight decay'),
              ('vit_cifar10_mse', 'ViT, MSE loss'), ('text_agnews', 'Text, AG News, wd 0.1, CE'),
              ('text_agnews_wd0', 'Text, no weight decay'), ('cnn_cifar10', 'Starter CNN, CIFAR-10')]
fig, ax = plt.subplots(2, 3, figsize=(13, 6))
for a, (run, title) in zip(ax.ravel(), RUN_TITLES):
    f = os.path.join('runs', run, 'history.csv')
    if not os.path.exists(f):
        continue
    h = pd.read_csv(f)
    a.plot(h['epoch'], 100 * h['train_accuracy'], color=BLUE, label='train')
    a.plot(h['epoch'], 100 * h['test_accuracy'], color=ORANGE, label='test')
    for e in [66, 133]:
        a.axvline(e, color=INK2, lw=0.8, ls=':')
    a.set_title(title, fontsize=11); a.set_xlabel('epoch'); a.set_ylabel('accuracy (%)')
ax[0, 0].legend(loc='lower right')
fig.tight_layout()
save(fig, OUT, 'training_all')

# %% 5. Learning-rate schedule (same formula as learning_rate_at in train.py)
epochs = np.arange(1, 201)
lr_t = np.array([1e-3 * min(1, e / 5) * 0.1 ** ((e > 66) + (e > 133)) for e in epochs])
lr_c = np.array([0.05 * 0.1 ** ((e > 66) + (e > 133)) for e in epochs])
fig, ax = plt.subplots(1, 1, figsize=(7, 2.8))
ax.semilogy(epochs, lr_t, color=BLUE, label='transformers (AdamW, peak $10^{-3}$, 5 warm-up epochs)')
ax.semilogy(epochs, lr_c, '--', color=ORANGE, label='starter CNN (SGD, $0.05$)')
ax.set_xlabel('epoch'); ax.set_ylabel('learning rate'); ax.legend(fontsize=9, loc='lower left')
ax.set_title('Learning-rate schedule: x0.1 after epochs 66 and 133', fontsize=11)
fig.tight_layout()
save(fig, OUT, 'lr_schedule')

print('mean length %.2f, median %d, truncated %.2f%%, unknown-word rate %.2f%%'
      % (lengths.mean(), np.median(lengths), 100 * (lengths > 64).mean(),
         100 * (Xtr == 1).sum().item() / (Xtr > 0).sum().item()))
print('done')
