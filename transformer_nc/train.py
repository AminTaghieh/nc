"""
train.py  --  train a network to the terminal phase of training (TPT).

Same structure as the starter code (main.py --train):
    python train.py -p runs/vit_cifar10        (the folder must contain config.yaml)
saves
    runs/vit_cifar10/models/<epoch>.pt          checkpoints at the epochs in Logging:log-epochs
    runs/vit_cifar10/models/final.pt
    runs/vit_cifar10/history.csv                loss / accuracy / learning rate of every epoch

Advisor's rules of thumb for Neural Collapse, all set in config.yaml:
    * weight decay is necessary            (Optimizer:weight-decay)
    * train long: ~200 epochs, >= 100      (Optimizer:epochs)
    * use a large learning rate            (Optimizer:lr)
"""
# %% 0. Imports
import os
import time
import argparse
import yaml
import pandas as pd
import torch
import torch.nn.functional as F

from nc_data import load_dataset
from nc_models import build_model


# %% 1. Helper functions
def compute_loss(outputs, targets, loss_name, C):
    # outputs: B x C logits,  targets: B integer labels
    if loss_name == 'mse':
        # exactly like the starter: nn.MSELoss() on one-hot targets (mean over B*C entries)
        return F.mse_loss(outputs, F.one_hot(targets, C).float())
    else:
        return F.cross_entropy(outputs, targets)


def learning_rate_at(epoch, opt_config):
    # Learning-rate schedule (epoch = 1, 2, ..., epochs):
    #   linear warm-up for `warmup-epochs` epochs, then the starter's step decay:
    #   multiply by `lr-decay` at epochs  epochs/S, 2*epochs/S, ...   (S = lr-decay-steps)
    lr = opt_config['lr']
    E = opt_config['epochs']
    S = opt_config['lr-decay-steps']
    warmup = opt_config.get('warmup-epochs', 0)
    if warmup > 0 and epoch <= warmup:
        lr = lr * epoch / warmup
    milestones = [i * E // S for i in range(1, S)]
    for m in milestones:
        if epoch > m:
            lr = lr * opt_config['lr-decay']
    return lr


@torch.no_grad()
def evaluate(model, X, Y, loss_name, C, batch_size=1000):
    # loss and accuracy on a whole dataset (no gradient, chunk by chunk)
    model.eval()
    total_loss, correct = 0.0, 0
    for start in range(0, len(Y), batch_size):
        x = X[start:start + batch_size]
        y = Y[start:start + batch_size]
        out = model(x).float()
        total_loss += compute_loss(out, y, loss_name, C).item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
    model.train()
    return total_loss / len(Y), correct / len(Y)


def save_checkpoint(model, epoch, train_loss, train_acc, save_dir, name):
    torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch,
                    train_loss=train_loss, train_accuracy=train_acc),
               os.path.join(save_dir, 'models', name))


# %% 2. Main program
parser = argparse.ArgumentParser(description='Train a network to study neural collapse')
parser.add_argument('-p', '--path', default='.', type=str, help='Folder containing config.yaml')

if __name__ == '__main__':
    args = parser.parse_args()
    with open(os.path.join(args.path, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    data_config = config['Data']
    model_config = config['Model']
    opt_config = config['Optimizer']
    log_config = config['Logging']

    torch.manual_seed(config.get('seed', 0))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(os.path.join(args.path, 'models'), exist_ok=True)

    # %% 2a. Data: the whole dataset lives on the GPU as one tensor
    Xtr, Ytr, Xte, Yte, info = load_dataset(data_config)
    Xtr, Ytr, Xte, Yte = Xtr.to(device), Ytr.to(device), Xte.to(device), Yte.to(device)
    N = len(Ytr)
    C = model_config['num-classes']
    batch_size = data_config['batch-size']
    num_batches = N // batch_size          # drop the last incomplete batch (like drop_last=True)

    # %% 2b. Model
    model = build_model(model_config, info).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print('=' * 60)
    print('Model %s with %.2f M parameters on %s (%d train / %d test samples)'
          % (model_config['model-type'], num_params / 1e6, data_config['dataset-id'], N, len(Yte)))
    print(config)
    print('=' * 60)

    # %% 2c. Optimizer (SGD exactly as in the starter, or AdamW for transformers)
    if opt_config['optimizer'].lower() == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=opt_config['lr'],
                                    momentum=opt_config['momentum'],
                                    weight_decay=opt_config['weight-decay'])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt_config['lr'],
                                      betas=(0.9, 0.999),
                                      weight_decay=opt_config['weight-decay'])
    loss_name = opt_config['loss'].lower()
    use_amp = opt_config.get('amp', True) and device == 'cuda'

    # %% 2d. Training loop
    epochs = opt_config['epochs']
    log_epochs = log_config['log-epochs']
    history = []

    if 0 in log_epochs:                                      # the network at initialisation
        save_checkpoint(model, 0, float('nan'), float('nan'), args.path, '0.pt')

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        lr = learning_rate_at(epoch, opt_config)
        for group in optimizer.param_groups:
            group['lr'] = lr

        perm = torch.randperm(N, device=device)              # reshuffle every epoch
        sum_loss, sum_correct = 0.0, 0
        for b in range(num_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            x, y = Xtr[idx], Ytr[idx]

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                outputs = model(x)
            outputs = outputs.float()
            loss = compute_loss(outputs, y, loss_name, C)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if torch.isnan(loss):
                raise RuntimeError('Loss is NaN. The model diverged. Try reducing lr...')
            sum_loss += loss.item() * len(y)
            sum_correct += (outputs.argmax(dim=1) == y).sum().item()

        train_loss = sum_loss / (num_batches * batch_size)
        train_acc = sum_correct / (num_batches * batch_size)
        test_loss, test_acc = evaluate(model, Xte, Yte, loss_name, C)
        history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss, train_accuracy=train_acc,
                            test_loss=test_loss, test_accuracy=test_acc,
                            minutes=(time.time() - t_start) / 60))

        if epoch % log_config['print-interval'] == 0 or epoch == 1:
            print('Epoch %3d | lr %.2e | train loss %.5f acc %.4f | test loss %.4f acc %.4f | %.1f min'
                  % (epoch, lr, train_loss, train_acc, test_loss, test_acc, (time.time() - t_start) / 60),
                  flush=True)

        if epoch in log_epochs:
            save_checkpoint(model, epoch, train_loss, train_acc, args.path, '%d.pt' % epoch)
            pd.DataFrame(history).to_csv(os.path.join(args.path, 'history.csv'), index=False)

        # same safety check as the starter: stop if the model is not learning at all
        if epoch > 20 and train_acc < 1.5 / C:
            print('Ending training early: training accuracy is too low. Change lr / weight decay.')
            break

    save_checkpoint(model, epoch, train_loss, train_acc, args.path, 'final.pt')
    pd.DataFrame(history).to_csv(os.path.join(args.path, 'history.csv'), index=False)
    print('Done. Final train acc %.4f, test acc %.4f, total %.1f min'
          % (train_acc, test_acc, (time.time() - t_start) / 60))
