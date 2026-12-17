"""
test_metrics.py  --  checks that the math in nc_metrics.py is right.

    python test_metrics.py

Each test builds a small example with a known answer and compares the result with it.
"""
import numpy as np
import torch
from scipy.sparse.linalg import svds
import nc_metrics as ncm
from nc_models import Attention

torch.manual_seed(0)
results = []


def report(name, ok, detail):
    results.append((name, ok, detail))
    print('[%s] %s : %s' % ('PASS' if ok else 'FAIL', name, detail))


# ---------------------------------------------------------------------
# Test 1: NC1 of nc_metrics (small (C-1)x(C-1) trick) == starter code NC1 (big d x d matrices + svds)
# ---------------------------------------------------------------------
C, d, n_per = 10, 64, 200
Y = torch.arange(C).repeat_interleave(n_per)
H = torch.randn(C, d)[Y] * 3 + torch.randn(C * n_per, d)          # class means + noise
H = H.double()

# starter code, written out (main.py, measure_one_epoch)
mean = [H[Y == c].mean(0) for c in range(C)]
M = torch.stack(mean).T
Sw = sum(((H[Y == c] - mean[c]).T @ (H[Y == c] - mean[c])) for c in range(C)) / len(Y)
muG = M.mean(1, keepdim=True)
Sb = (M - muG) @ (M - muG).T / C
eigvec, eigval, _ = svds(Sb.numpy(), k=C - 1)
starter_nc1 = np.trace(Sw.numpy() @ eigvec @ np.diag(eigval ** (-1)) @ eigvec.T)
fast_nc1 = ncm.nc1(H, Y, C)
report('NC1 equals the starter-code formula', abs(fast_nc1 - starter_nc1) / starter_nc1 < 1e-8,
       'nc_metrics = %.10f, starter = %.10f' % (fast_nc1, starter_nc1))

# ---------------------------------------------------------------------
# Test 2: perfect neural collapse gives NC1 = 0, NC2 = 0, NC3 = 0, NC4 = 0
# ---------------------------------------------------------------------
# simplex ETF: columns of sqrt(C/(C-1)) (I - 11^T/C), embedded in d dimensions
ETF = torch.zeros(d, C, dtype=torch.float64)
ETF[:C, :] = (torch.eye(C) - torch.ones(C, C) / C).double() * (C / (C - 1)) ** 0.5
H_nc = ETF[:, Y].T + 1e-9 * torch.randn(len(Y), d).double()        # every sample = its class mean
W_nc = ETF.T * 2.0                                                  # classifier = scaled means
logits = H_nc @ W_nc.T
m = ncm.neural_collapse_metrics(H_nc, Y, logits, W_nc, C)
ok = m['Sw_invSb'] < 1e-12 and m['cos_M'] < 1e-6 and m['norm_M_CoV'] < 1e-6 and \
     m['W_M_dist'] < 1e-10 and m['NCC_mismatch'] == 0
report('Perfect collapse gives NC1..NC4 = 0', ok,
       'NC1 %.1e, cos_M %.1e, normCoV %.1e, NC3 %.1e, NC4 %.1e'
       % (m['Sw_invSb'], m['cos_M'], m['norm_M_CoV'], m['W_M_dist'], m['NCC_mismatch']))

# ---------------------------------------------------------------------
# Test 3: token ANOVA:  Between + WithinClass + WithinSeq = Total   (also with padding)
# ---------------------------------------------------------------------
B, T, dd, C4 = 300, 16, 32, 4
y = torch.randint(0, C4, (B,))
X = torch.randn(B, T, dd) + 2 * torch.randn(C4, 1, dd)[y] + torch.randn(B, 1, dd)
mask = (torch.arange(T)[None, :] < torch.randint(3, T + 1, (B,))[:, None]).float()
acc = ncm.new_anova_accumulator(C4, dd, 'cpu')
ncm.anova_accumulate(acc, X[:150], mask[:150], y[:150], C4)        # two batches
ncm.anova_accumulate(acc, X[150:], mask[150:], y[150:], C4)
res = ncm.anova_finish(acc)
# brute force: list all real tokens
tokens, tok_class, tok_seq = [], [], []
for i in range(B):
    for t in range(T):
        if mask[i, t] > 0:
            tokens.append(X[i, t]); tok_class.append(int(y[i])); tok_seq.append(i)
Xt = torch.stack(tokens).double()
tok_class = torch.tensor(tok_class); tok_seq = torch.tensor(tok_seq)
muG = Xt.mean(0)
mu_c = torch.stack([Xt[tok_class == c].mean(0) for c in range(C4)])
mu_i = torch.stack([Xt[tok_seq == i].mean(0) for i in range(B)])
total = ((Xt - muG) ** 2).sum(1).mean()
within_seq = ((Xt - mu_i[tok_seq]) ** 2).sum(1).mean()
ok = abs(res['anova_check'] - 1) < 1e-10 and abs(res['total_var'] - total.item()) < 1e-8 and \
     abs(res['frac_within_seq'] - (within_seq / total).item()) < 1e-10
report('ANOVA fractions add up to 1 and match brute force', ok,
       'sum of fractions = %.12f, total %.6f vs %.6f' % (res['anova_check'], res['total_var'], total))

# ---------------------------------------------------------------------
# Test 4: approximate rank on matrices with known spectrum
# ---------------------------------------------------------------------
s = torch.tensor([[3.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
k = ncm.approx_rank(s, 0.9).tolist()
report('approx_rank: energies (9,1,0,0) -> 1 ; (1,1,1,1) -> 4', k == [1, 4], str(k))

# a uniform attention matrix (every row = 1/T) has rank 1
A = torch.full((1, 1, 8, 8), 1 / 8)
r = ncm.attention_metrics(A, torch.ones(1, 8))
report('Uniform attention: rank 1, entropy 1', r['attn_max_rank'] == 1 and abs(r['attn_entropy'] - 1) < 1e-9,
       'rank %.1f, entropy %.4f' % (r['attn_max_rank'], r['attn_entropy']))
A = torch.eye(8)[None, None]
r = ncm.attention_metrics(A, torch.ones(1, 8))
report('Identity attention: rank 8, entropy 0', r['attn_max_rank'] == 8 and r['attn_entropy'] < 1e-9,
       'rank %.1f, entropy %.4f' % (r['attn_max_rank'], r['attn_entropy']))

# ---------------------------------------------------------------------
# Test 5: if all tokens of a sequence are equal, attention is rank 1
# ---------------------------------------------------------------------
att = Attention(32, 4).double()
x = torch.randn(1, 1, 32).double().repeat(1, 10, 1)                # 10 identical tokens
with torch.no_grad():
    _, A = att(x, torch.ones(1, 10).double())
r = ncm.attention_metrics(A, torch.ones(1, 10))
sv = torch.linalg.svdvals(A[0, 0])
report('Identical tokens -> rank-1 attention (Lemma 1)', r['attn_max_rank'] == 1 and sv[1] < 1e-12,
       'max rank %.1f, second singular value %.1e' % (r['attn_max_rank'], sv[1]))

# ---------------------------------------------------------------------
# Test 6: token rank of a sequence whose tokens lie on a line is 1, cosine of equal tokens is 1
# ---------------------------------------------------------------------
v = torch.randn(1, 1, 16)
Xline = torch.randn(1, 12, 1) * v + 5 * torch.randn(1, 1, 16)
r = ncm.token_rank_metrics(Xline, torch.ones(1, 12))
Xsame = v.repeat(1, 12, 1)
r2 = ncm.token_rank_metrics(Xsame, torch.ones(1, 12))
report('Token rank of points on a line = 1 ; cosine of identical tokens = 1',
       r['token_rank'] == 1 and abs(r2['token_cos'] - 1) < 1e-9,
       'rank %.1f, cos %.6f' % (r['token_rank'], r2['token_cos']))

print('\n%d / %d tests passed' % (sum(ok for _, ok, _ in results), len(results)))
with open('test_results.txt', 'w') as f:
    for name, ok, detail in results:
        f.write('%s | %s | %s\n' % ('PASS' if ok else 'FAIL', name, detail))
