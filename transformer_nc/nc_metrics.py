"""
nc_metrics.py  --  every measured quantity, one function each.

Notation
    H  : N x d   feature matrix (row n = feature vector h_n of sample n)
    Y  : N       labels in {0, ..., C-1}
    mu_c       : class mean   (1/N_c) sum_{n in class c} h_n
    mu_G       : global mean  (1/C) sum_c mu_c       (as in the starter code)
    M          : d x C matrix whose column c is  mu_c - mu_G     (centered class means)
    W          : C x d classifier weights

Neural Collapse (Papyan, Han & Donoho 2020), measured exactly like the starter code:
    NC1  within-class variability collapse     Sw_invSb = tr( Sw Sb^+ )             -> 0
    NC2  class means form a simplex ETF        norm CoV -> 0,  cos(mu_c, mu_c') -> -1/(C-1)
    NC3  classifier aligns with class means    || W^T/||W||_F - M/||M||_F ||_F^2     -> 0
    NC4  classifier = nearest class center     fraction of disagreements             -> 0
Plus the token / attention quantities needed for transformers (variance split, ranks, entropy).
"""
import torch


# =====================================================================
# Basic statistics
# =====================================================================
def class_means(H, Y, C):
    # returns mu : d x C   (column c = mean of the features of class c)
    d = H.shape[1]
    mu = torch.zeros(d, C, dtype=H.dtype, device=H.device)
    for c in range(C):
        mu[:, c] = H[Y == c].mean(dim=0)
    return mu


def approx_rank(s, tau=0.9):
    # s : (...) x k  singular values.
    # smallest k such that the top-k singular values hold a fraction tau of the energy:
    #     sum_{i<=k} s_i^2  >=  tau * sum_i s_i^2          (Sanyal et al., attention collapse)
    energy = s ** 2
    cumulative = torch.cumsum(energy, dim=-1) / energy.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return (cumulative < tau - 1e-9).sum(dim=-1) + 1


def stable_rank(Wmat):
    # srank(W) = ||W||_F^2 / ||W||_2^2   (a smooth version of the rank: 1 <= srank <= rank)
    s = torch.linalg.svdvals(Wmat.double())
    return ((s ** 2).sum() / s[0] ** 2).item()


# =====================================================================
# NC1 - NC4 (same definitions as measure_one_epoch in the starter main.py)
# =====================================================================
def nc1(H, Y, C):
    """
    NC1 = tr( Sw Sb^+ )   with
        Sw = (1/N) sum_n (h_n - mu_{y_n})(h_n - mu_{y_n})^T        within-class covariance (d x d)
        Sb = (1/C) sum_c (mu_c - mu_G)(mu_c - mu_G)^T = M M^T / C    between-class covariance (d x d)

    Trick (exact): Sb has rank C-1.  With the thin SVD  M = U S V^T  (keep C-1 columns),
        Sb^+ = U diag(C / s^2) U^T     so     tr(Sw Sb^+) = tr( (U^T Sw U) diag(C / s^2) ).
    U^T Sw U is only (C-1) x (C-1), so the big d x d matrices are never built.
    """
    H = H.double()
    N = H.shape[0]
    mu = class_means(H, Y, C)                         # d x C
    mu_G = mu.mean(dim=1, keepdim=True)               # d x 1
    M = mu - mu_G                                     # d x C
    U, s, _ = torch.linalg.svd(M, full_matrices=False)
    U = U[:, :C - 1]                                  # d x (C-1)
    s = s[:C - 1]
    deviations = H - mu[:, Y].T                       # N x d     h_n - mu_{y_n}
    P = deviations @ U                                # N x (C-1)
    Sw_small = P.T @ P / N                            # (C-1) x (C-1) = U^T Sw U
    return torch.trace(Sw_small @ torch.diag(C / s ** 2)).item()


def ncc_predictions(H, mu):
    # nearest class center:  argmin_c || h_n - mu_c ||
    dist = torch.cdist(H.double(), mu.T.double())     # N x C
    return dist.argmin(dim=1)


def coherence(V):
    # V : d x C with unit-norm columns.  Average over c != c' of | cos(v_c, v_c') + 1/(C-1) |
    # For a simplex ETF every cosine equals -1/(C-1), so the value is 0.
    C = V.shape[1]
    G = V.T @ V + 1.0 / (C - 1)
    G = G - torch.diag(torch.diag(G))
    return (G.abs().sum() / (C * (C - 1))).item()


def neural_collapse_metrics(H, Y, logits, W, C):
    """All four NC properties of the last layer.  H: N x d,  logits: N x C,  W: C x d."""
    H = H.double()
    W = W.double()
    mu = class_means(H, Y, C)                         # d x C
    mu_G = mu.mean(dim=1, keepdim=True)
    M = mu - mu_G                                     # d x C  centered class means

    out = {}
    out['Sw_invSb'] = nc1(H, Y, C)                                    # NC1

    M_norms = M.norm(dim=0)                                           # C norms ||mu_c - mu_G||
    W_norms = W.norm(dim=1)                                           # C norms ||w_c||
    out['norm_M_CoV'] = (M_norms.std() / M_norms.mean()).item()       # NC2 equinorm (means)
    out['norm_W_CoV'] = (W_norms.std() / W_norms.mean()).item()       # NC2 equinorm (classifier)
    out['cos_M'] = coherence(M / M_norms)                             # NC2 equiangular (means)
    out['cos_W'] = coherence(W.T / W_norms)                           # NC2 equiangular (classifier)

    W_hat = W.T / W.norm()                                            # d x C, Frobenius norm 1
    M_hat = M / M.norm()
    out['W_M_dist'] = ((W_hat - M_hat).norm() ** 2).item()            # NC3 self-duality

    net_pred = logits.argmax(dim=1)
    ncc_pred = ncc_predictions(H, mu)
    out['NCC_mismatch'] = (net_pred != ncc_pred).double().mean().item()   # NC4
    out['accuracy'] = (net_pred == Y).double().mean().item()
    return out


# =====================================================================
# Token-level analysis of variance (ANOVA) for one layer
# =====================================================================
def new_anova_accumulator(C, d, device):
    # running sums, filled batch by batch (float64 to avoid round-off)
    z = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)
    return {'sum_sq': z(()), 'within_seq': z(()), 'seq_sq': z(()),
            'class_sum': z(C, d), 'class_count': z(C)}


def anova_accumulate(acc, X, mask, y, C):
    """
    X : B x T x d  token representations of one layer,  mask : B x T,  y : B.
    Every token t of sequence i (class c) is labelled with the class c of its sequence.
        mu_i = mean of the tokens of sequence i
        mu_c = mean of all tokens of class c,   mu_G = mean of all tokens
    """
    X = X.double()
    m = mask.double().unsqueeze(-1)                          # B x T x 1
    n_i = m.sum(dim=1)                                       # B x 1   number of tokens of sequence i
    mu_i = (X * m).sum(dim=1) / n_i                          # B x d   sequence means

    acc['sum_sq'] += ((X ** 2).sum(-1) * mask).sum()                              # sum ||x||^2
    acc['within_seq'] += (((X - mu_i[:, None, :]) ** 2).sum(-1) * mask).sum()     # sum ||x - mu_i||^2
    acc['seq_sq'] += (n_i[:, 0] * (mu_i ** 2).sum(-1)).sum()                      # sum_i n_i ||mu_i||^2
    for c in range(C):
        sel = (y == c)
        acc['class_sum'][c] += (X[sel] * m[sel]).sum(dim=(0, 1))
        acc['class_count'][c] += n_i[sel].sum()


def anova_finish(acc):
    """
    TotalVar = BetweenClass + WithinClass + WithinSeq    (exact: the cross terms vanish because deviations from a mean sum to zero)
        TotalVar      = mean over tokens ||x - mu_G||^2
        BetweenClass  = mean over tokens ||mu_c - mu_G||^2
        WithinClass   = mean over tokens ||mu_i - mu_c||^2
        WithinSeq     = mean over tokens ||x - mu_i||^2
    """
    Ntok = acc['class_count'].sum()
    mu_G = acc['class_sum'].sum(dim=0) / Ntok
    mu_c = acc['class_sum'] / acc['class_count'][:, None]
    class_sq = (acc['class_count'] * (mu_c ** 2).sum(-1)).sum()     # sum_c n_c ||mu_c||^2
    total = acc['sum_sq'] / Ntok - (mu_G ** 2).sum()
    between = class_sq / Ntok - (mu_G ** 2).sum()
    within_class = (acc['seq_sq'] - class_sq) / Ntok
    within_seq = acc['within_seq'] / Ntok
    return {'total_var': total.item(),
            'frac_between': (between / total).item(),
            'frac_within_class': (within_class / total).item(),
            'frac_within_seq': (within_seq / total).item(),
            'anova_check': ((between + within_class + within_seq) / total).item()}   # must be 1


# =====================================================================
# Rank of token sequences and of attention matrices
# =====================================================================
def token_rank_metrics(X, mask, tau=0.9):
    """
    For every sequence i:  Xc_i = X_i - 1 mu_i^T   (T x d, tokens centered within the sequence).
    Returns the averages over sequences of
        approx rank k_tau(Xc_i)          (how many directions the tokens spread over)
        stable rank of Xc_i
        mean pairwise cosine similarity between the tokens of a sequence (1 = all identical)
    Padding rows are set to 0; that adds zero singular values and changes nothing.
    (Computed on the CPU: thousands of small SVDs are much faster there than on the GPU.)
    """
    X = X.double().cpu()
    mask = mask.cpu()
    m = mask.double().unsqueeze(-1)
    n_i = m.sum(dim=1)
    mu_i = (X * m).sum(dim=1, keepdim=True) / n_i[:, None, :]
    Xc = (X - mu_i) * m
    s = torch.linalg.svdvals(Xc)                                        # B x min(T, d)
    k = approx_rank(s, tau).double()
    srank = (s ** 2).sum(-1) / (s[:, 0] ** 2).clamp_min(1e-30)

    Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-12) * m          # unit tokens
    G = Xn @ Xn.transpose(1, 2)                                         # B x T x T cosines
    n = n_i[:, 0]
    cos = (G.sum(dim=(1, 2)) - n) / (n * (n - 1)).clamp_min(1)
    return {'token_rank': k.mean().item(), 'token_srank': srank.mean().item(),
            'token_cos': cos.mean().item()}


def attention_metrics(A, mask, tau=0.9):
    """
    A : B x H x T x T attention matrices of one layer (rows sum to 1).
    Rank as in Sanyal et al.:  Rank(h) = average over sequences of k_tau(A),  MaxRank = max_h Rank(h).
    Also the normalised row entropy  -sum_j a_ij log a_ij / log(T_i)  (1 = uniform, 0 = one-hot).
    """
    A = A.double().cpu()
    mask = mask.cpu()
    rows = mask.double()[:, None, :, None]                              # zero the rows of padding queries
    A = A * rows
    s = torch.linalg.svdvals(A)                                         # B x H x T
    k = approx_rank(s, tau).double()                                    # B x H
    rank_per_head = k.mean(dim=0)                                       # H

    n = mask.double().sum(dim=1)                                        # B
    plogp = torch.where(A > 0, A * torch.log(A.clamp_min(1e-30)), torch.zeros_like(A))
    entropy_rows = -plogp.sum(dim=-1)                                   # B x H x T
    entropy = (entropy_rows * mask.double()[:, None, :]).sum(-1) / n[:, None]    # B x H
    entropy = entropy / torch.log(n.clamp_min(2))[:, None]
    return {'attn_rank_per_head': rank_per_head.cpu().numpy(),
            'attn_max_rank': rank_per_head.max().item(),
            'attn_mean_rank': rank_per_head.mean().item(),
            'attn_entropy': entropy.mean().item()}
