"""
measure.py  --  measure Neural Collapse for every saved checkpoint.

    python measure.py -p runs/vit_cifar10

Writes into runs/vit_cifar10/measurements/
    last_layer.csv     one row per epoch : NC1, NC2, NC3, NC4, accuracies         (full train set)
    layers.csv         one row per (epoch, layer): NC1, NCC accuracy, ANOVA,
                       token rank, attention rank, weight stable ranks           (balanced subset)
    attention_heads.csv  one row per (epoch, layer, head): attention rank
    viz_<epoch>.pt     small arrays for the pictures (2-D projections, attention maps, cosines)
"""
# %% 0. Imports
import os
import argparse
import yaml
import pandas as pd
import torch

from nc_data import load_dataset, balanced_subset
from nc_models import build_model
import nc_metrics as ncm


# %% 1. Getting features out of the networks
@torch.no_grad()
def transformer_last_layer(model, X, batch_size=500):
    # h (N x d) = classifier input, logits (N x C)
    H, logits = [], []
    for start in range(0, X.shape[0], batch_size):
        out, cache = model(X[start:start + batch_size], keep=True)
        H.append(cache['h'].cpu())
        logits.append(out.cpu())
    return torch.cat(H), torch.cat(logits)


@torch.no_grad()
def cnn_all_layers(model, X, batch_size):
    # explicit forward pass through the starter CNN, keeping every block output
    feats = [[], [], [], []]
    logits = []
    for start in range(0, X.shape[0], batch_size):
        x = X[start:start + batch_size]
        f1 = model.conv1_block(x)
        f2 = model.conv2_block(f1)
        f3 = model.conv3_block(f2)
        f4 = model.conv4_block(f3)                       # input of the classifier conv5
        out = model.conv5_block(f4).flatten(start_dim=1)
        for l, f in enumerate([f1, f2, f3, f4]):
            feats[l].append(f.flatten(start_dim=1).cpu())
        logits.append(out.cpu())
    return [torch.cat(f) for f in feats], torch.cat(logits)


def project_three_classes(H, Y, classes, per_class=200):
    # 2-D picture: project the features of 3 classes onto the plane of their 3 class means.
    # Under neural collapse the points shrink onto the 3 corners of an equilateral triangle.
    H = H.double()
    mus = torch.stack([H[Y == c].mean(dim=0) for c in classes], dim=1)   # d x 3
    center = mus.mean(dim=1, keepdim=True)
    U, _, _ = torch.linalg.svd(mus - center, full_matrices=False)
    U = U[:, :2]                                                         # d x 2 orthonormal basis
    pts, labels = [], []
    for c in classes:
        Hc = H[Y == c][:per_class]
        pts.append((Hc - center.T) @ U)
        labels.append(torch.full((Hc.shape[0],), c))
    P = torch.cat(pts)
    scale = ((mus - center).T @ U).norm(dim=1).mean()                    # distance mean -> center
    return (P / scale).float(), torch.cat(labels)


def class_mean_cosines(H, Y, C):
    mu = ncm.class_means(H.double(), Y, C)
    M = mu - mu.mean(dim=1, keepdim=True)
    M = M / M.norm(dim=0)
    return (M.T @ M).float()                                             # C x C


# %% 2. Measurement of one transformer checkpoint
@torch.no_grad()
def measure_transformer(model, Xtr, Ytr, Xte, Yte, sub_idx, rank_idx, C, epoch, viz_classes):
    model.eval()
    L = model.depth
    device = Xtr.device

    # ---- (a) Last layer on the FULL training set: NC1 - NC4 ---------------------------------
    H, logits = transformer_last_layer(model, Xtr)
    W = model.classifier.weight.detach().cpu()
    row = ncm.neural_collapse_metrics(H, Ytr.cpu(), logits, W, C)
    row['epoch'] = epoch
    _, logits_te = transformer_last_layer(model, Xte)
    row['test_accuracy'] = (logits_te.argmax(1) == Yte.cpu()).double().mean().item()
    last_row = row
    viz = {'last_proj': project_three_classes(H, Ytr.cpu(), viz_classes),
           'last_cos': class_mean_cosines(H, Ytr.cpu(), C)}

    # ---- (b) Every layer on a balanced subset of the training set ---------------------------
    Xs, Ys = Xtr[sub_idx], Ytr[sub_idx]
    d = H.shape[1]
    pooled = [[] for _ in range(L + 1)]                  # sequence features per layer
    anova = [ncm.new_anova_accumulator(C, d, device) for _ in range(L + 1)]
    for start in range(0, len(Ys), 500):
        x, y = Xs[start:start + 500], Ys[start:start + 500]
        _, cache = model(x, keep=True)
        m = cache['mask'].unsqueeze(-1)
        for l in range(L + 1):
            Xl = cache['X'][l]                           # B x T x d   residual stream after block l
            pooled[l].append(((Xl * m).sum(1) / m.sum(1)).cpu())
            ncm.anova_accumulate(anova[l], Xl, cache['mask'], y, C)

    # test-set sequence features per layer (for nearest-class-center TEST accuracy)
    pooled_te = [[] for _ in range(L + 1)]
    for start in range(0, len(Yte), 500):
        _, cache = model(Xte[start:start + 500], keep=True)
        m = cache['mask'].unsqueeze(-1)
        for l in range(L + 1):
            pooled_te[l].append(((cache['X'][l] * m).sum(1) / m.sum(1)).cpu())

    # token ranks and attention ranks on a smaller balanced subset
    _, cache_r = model(Xtr[rank_idx], keep=True)

    layer_rows, head_rows = [], []
    viz['layer_proj'] = []
    viz['attn_example'] = []
    for l in range(L + 1):
        Hl = torch.cat(pooled[l])
        Hl_te = torch.cat(pooled_te[l])
        mu = ncm.class_means(Hl.double(), Ys.cpu(), C)
        r = {'epoch': epoch, 'layer': l}
        r['NC1'] = ncm.nc1(Hl, Ys.cpu(), C)
        r['ncc_train_acc'] = (ncm.ncc_predictions(Hl, mu) == Ys.cpu()).double().mean().item()
        r['ncc_test_acc'] = (ncm.ncc_predictions(Hl_te, mu) == Yte.cpu()).double().mean().item()
        r.update(ncm.anova_finish(anova[l]))
        r.update(ncm.token_rank_metrics(cache_r['X'][l], cache_r['mask']))
        viz['layer_proj'].append(project_three_classes(Hl, Ys.cpu(), viz_classes))

        if l >= 1:                                       # layer l has attention + weights
            att = ncm.attention_metrics(cache_r['A'][l - 1], cache_r['mask'])
            r['attn_max_rank'] = att['attn_max_rank']
            r['attn_mean_rank'] = att['attn_mean_rank']
            r['attn_entropy'] = att['attn_entropy']
            for h, rk in enumerate(att['attn_rank_per_head']):
                head_rows.append({'epoch': epoch, 'layer': l, 'head': h, 'rank': float(rk)})
            blk = model.blocks[l - 1]
            r['srank_Wq'] = ncm.stable_rank(blk.attn.Wq.weight)
            r['srank_Wk'] = ncm.stable_rank(blk.attn.Wk.weight)
            r['srank_Wv'] = ncm.stable_rank(blk.attn.Wv.weight)
            r['srank_Wo'] = ncm.stable_rank(blk.attn.Wo.weight)
            r['srank_W1'] = ncm.stable_rank(blk.fc1.weight)
            r['srank_W2'] = ncm.stable_rank(blk.fc2.weight)
            viz['attn_example'].append(cache_r['A'][l - 1][0].float().cpu())   # H x T x T, sample 0
        layer_rows.append(r)
    viz['example_length'] = int(cache_r['mask'][0].sum().item())
    viz['srank_classifier'] = ncm.stable_rank(model.classifier.weight)
    return last_row, layer_rows, head_rows, viz


# %% 3. Measurement of one checkpoint of the starter CNN
@torch.no_grad()
def measure_cnn(model, Xtr, Ytr, Xte, Yte, sub_idx, C, epoch, batch_size, viz_classes):
    model.eval()     # (BatchNorm in the starter uses batch statistics in eval mode too)
    feats, logits = cnn_all_layers(model, Xtr, batch_size)
    W = model.conv5_block.conv.weight.detach().cpu().view(C, -1)
    last_row = ncm.neural_collapse_metrics(feats[3], Ytr.cpu(), logits, W, C)
    last_row['epoch'] = epoch
    _, logits_te = cnn_all_layers(model, Xte, batch_size)
    last_row['test_accuracy'] = (logits_te.argmax(1) == Yte.cpu()).double().mean().item()
    viz = {'last_proj': project_three_classes(feats[3], Ytr.cpu(), viz_classes),
           'last_cos': class_mean_cosines(feats[3], Ytr.cpu(), C), 'layer_proj': []}
    del feats

    Ys = Ytr[sub_idx].cpu()
    feats_s, _ = cnn_all_layers(model, Xtr[sub_idx], batch_size)
    feats_te, _ = cnn_all_layers(model, Xte, batch_size)
    layer_rows = []
    for l in range(4):
        mu = ncm.class_means(feats_s[l].double(), Ys, C)
        r = {'epoch': epoch, 'layer': l + 1}
        r['NC1'] = ncm.nc1(feats_s[l], Ys, C)
        r['ncc_train_acc'] = (ncm.ncc_predictions(feats_s[l], mu) == Ys).double().mean().item()
        r['ncc_test_acc'] = (ncm.ncc_predictions(feats_te[l], mu) == Yte.cpu()).double().mean().item()
        layer_rows.append(r)
        viz['layer_proj'].append(project_three_classes(feats_s[l], Ys, viz_classes))
    return last_row, layer_rows, [], viz


# %% 4. Main program
parser = argparse.ArgumentParser(description='Measure neural collapse of saved checkpoints')
parser.add_argument('-p', '--path', default='.', type=str, help='Folder containing config.yaml')

if __name__ == '__main__':
    args = parser.parse_args()
    with open(os.path.join(args.path, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    data_config, model_config, log_config = config['Data'], config['Model'], config['Logging']
    meas_config = config['Measure']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = os.path.join(args.path, 'measurements')
    os.makedirs(out_dir, exist_ok=True)

    Xtr, Ytr, Xte, Yte, info = load_dataset(data_config)
    Xtr, Ytr, Xte, Yte = Xtr.to(device), Ytr.to(device), Xte.to(device), Yte.to(device)
    C = model_config['num-classes']
    sub_idx = balanced_subset(Ytr.cpu(), meas_config['per-class']).to(device)
    rank_idx = balanced_subset(Ytr.cpu(), meas_config['rank-per-class'], seed=1).to(device)
    rank_idx = rank_idx[torch.randperm(len(rank_idx), generator=torch.Generator().manual_seed(0)).to(device)]
    viz_classes = meas_config['viz-classes']

    last_rows, layer_rows, head_rows = [], [], []
    epochs = [e for e in log_config['log-epochs']
              if os.path.exists(os.path.join(args.path, 'models', '%d.pt' % e))]
    for epoch in epochs:
        print('Measuring epoch %d' % epoch, flush=True)
        model = build_model(model_config, info)
        ckpt = torch.load(os.path.join(args.path, 'models', '%d.pt' % epoch), map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(device)

        if model_config['model-type'].lower().startswith('netsimple'):
            out = measure_cnn(model, Xtr, Ytr, Xte, Yte, sub_idx, C, epoch,
                              data_config['batch-size'], viz_classes)
        else:
            out = measure_transformer(model, Xtr, Ytr, Xte, Yte, sub_idx, rank_idx, C, epoch, viz_classes)
        last_row, rows, heads, viz = out
        last_row['train_loss_ckpt'] = ckpt['train_loss']
        last_rows.append(last_row)
        layer_rows += rows
        head_rows += heads
        torch.save(viz, os.path.join(out_dir, 'viz_%d.pt' % epoch))
        print('   NC1 %.4g | NC2 %.3f %.3f | NC3 %.4f | NC4 %.4f | train acc %.4f | test acc %.4f'
              % (last_row['Sw_invSb'], last_row['norm_M_CoV'], last_row['cos_M'],
                 last_row['W_M_dist'], last_row['NCC_mismatch'], last_row['accuracy'],
                 last_row['test_accuracy']), flush=True)

        pd.DataFrame(last_rows).to_csv(os.path.join(out_dir, 'last_layer.csv'), index=False)
        pd.DataFrame(layer_rows).to_csv(os.path.join(out_dir, 'layers.csv'), index=False)
        if head_rows:
            pd.DataFrame(head_rows).to_csv(os.path.join(out_dir, 'attention_heads.csv'), index=False)
    print('Measurements saved in', out_dir)
