import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from typing import Dict

import yaml
import os
import tqdm
import pandas as pd
import numpy as np
from scipy.sparse.linalg import svds
import warnings

from model import NetSimpleConv, init_weights

import matplotlib.pyplot as plt

def load_dataset(config_params: Dict):
    im_size = config_params['im-size']
    padded_im_size = config_params['padded-im-size']
    batch_size = config_params['batch-size']

    tx = transforms.Compose([transforms.Pad((padded_im_size-im_size)//2), transforms.ToTensor(), transforms.Normalize(0.1307,0.3081)])
    train_data = datasets.MNIST(root='mnist', train=True, transform=tx, download=True)
    test_data = datasets.MNIST(root='mnist', train=False, transform=tx, download=True)
    trainloader = DataLoader(train_data, batch_size=batch_size)
    testloader = DataLoader(test_data, batch_size=batch_size)
    return trainloader, testloader

def compute_loss_accuracy(model: nn.Module, criterion: nn.Module, trainloader: DataLoader, testloader: DataLoader):
    device = next(iter(model.parameters())).device
    model.eval()

    train_loss = 0.0
    train_correct, train_samples = 0, 0
    with torch.no_grad():
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            targets = F.one_hot(targets, num_classes=model.target_dim).float()
            targets_class_idx = torch.argmax(targets, dim=-1)
            outputs = model(inputs)
            train_loss += criterion(outputs, targets).item()
            correct = torch.argmax(outputs, dim=-1).eq(targets_class_idx).sum().item()
            train_correct += correct
            train_samples += len(inputs)
    train_loss /= train_samples
    train_accuracy = train_correct/train_samples

    test_loss = 0.0
    test_correct, test_samples = 0, 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            targets = F.one_hot(targets, num_classes=model.target_dim).float()
            targets_class_idx = torch.argmax(targets, dim=-1)
            outputs = model(inputs)
            test_loss += criterion(outputs, targets).item()
            correct = torch.argmax(outputs, dim=-1).eq(targets_class_idx).sum().item()
            test_correct += correct
            test_samples += len(inputs)
    test_loss /= test_samples
    test_accuracy = test_correct/test_samples

    return train_loss, train_accuracy, test_loss, test_accuracy

def train_one_epoch(model: nn.Module, criterion: nn.Module, trainloader: DataLoader, optimizer: optim.Optimizer):

    device = next(iter(model.parameters())).device
    model.train()

    train_loss = 0.0
    tot_correct, tot_samples = 0, 0

    pbar_batch = tqdm.tqdm(trainloader, leave=False, mininterval=0.1)

    # Iterate over batches to train a single epoch
    for batch_idx, (inputs, targets) in enumerate(pbar_batch):
        # Load data
        inputs, targets = inputs.to(device), targets.to(device)
        targets = F.one_hot(targets, num_classes=model.target_dim).float()
        targets_class_idx = torch.argmax(targets, dim=-1)

        # Calculate loss and do gradient step
        optimizer.zero_grad()
        outputs = model(inputs)
        loss: torch.Tensor = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        if loss.isnan():
            print(f'Iter: {batch_idx} Loss: {loss.item():5.3E}')
            raise RuntimeError("Loss is NaN. Model will not train and has likely diverged. Try reducing lr...")
        
        correct = torch.argmax(outputs, dim=-1).eq(targets_class_idx).sum().item()
        tot_correct += correct
        tot_samples += len(inputs)

        train_loss += loss.item()

        pbar_batch.set_description(f'Loss: {loss.item():5.3E}  LR: {optimizer.param_groups[0]["lr"]:.2G} '
                                   f'Acc: {correct/len(inputs): <6.3G}')

    return train_loss / tot_samples, tot_correct / tot_samples

def train(model: nn.Module, criterion: nn.Module, trainloader: DataLoader, testloader: DataLoader, \
          optimizer: optim.Optimizer, scheduler: optim.lr_scheduler._LRScheduler, \
          epochs: int, logging: Dict, save_dir: str):

    train_losses = []
    train_accuracies = []


    if not os.path.isdir(os.path.join(save_dir, 'models')):
        os.makedirs(os.path.join(save_dir, 'models'))

    save_epochs = logging['log-epochs']
    print_every = logging['print-interval']

    for epoch in range(epochs):
        optimizer.zero_grad()

        epoch_train_loss, epoch_train_accuracy = train_one_epoch(model, criterion, trainloader, optimizer)
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_accuracy)

        scheduler.step()
        
        # Break out if the model is not learning

        if epoch > 20 and epoch_train_accuracy < 1.5*(1/model.target_dim)\
                or epoch == 100 and epoch_train_accuracy < 0.2:
            warnings.warn(
                f"Ending training early because training accuracy is too low or plateau achieved"
                f"\n\tEpoch: {epoch}"
                f"\n\tTrain loss: {epoch_train_loss: .5f}"
                # f"\n\tTarget Covariance: {target_cov_mag.item(): .5f}"
                f"Try changing the learning rate or reducing weight decay."
            )
            break

        if epoch % print_every == 0:
            train_loss, train_accuracy, test_loss, test_accuracy = compute_loss_accuracy(model, criterion, trainloader, testloader)
            print(f'Epoch: {epoch} \n \t Train Loss: {train_loss: .5f}, Train Accuracy: {train_accuracy: .5f} \
                    \n \t Test Loss: {test_loss: .5f}, Test Accuracy: {test_accuracy: .5f}')

        if epoch+1 in save_epochs:
            torch.save(dict(model_state_dict=model.state_dict(), 
                            train_loss=train_losses[-1], 
                            train_accuracy=train_accuracies[-1]), os.path.join(save_dir, f'models/{epoch+1}.pt'))
            
    torch.save(dict(model_state_dict=model.state_dict(), 
                    train_losses=train_losses, 
                    train_accuracies=train_accuracies), os.path.join(save_dir, f'models/final.pt'))

    train_loss, train_accuracy, test_loss, test_accuracy = compute_loss_accuracy(model, criterion, trainloader, testloader)
    print(f'Final \n \t Train Loss: {train_loss: .5f}, Train Accuracy: {train_accuracy: .5f} \
            \n \t Test Loss: {test_loss: .5f}, Test Accuracy: {test_accuracy: .5f}')

    return train_losses, train_accuracies

def measure_one_epoch(model: nn.Module, dataloader: DataLoader, epoch: int):
    device = next(iter(model.parameters())).device

    measurement = {'epoch': epoch}

    N             = [0 for _ in range(model.target_dim)]
    mean          = [0 for _ in range(model.target_dim)]
    Sw            = 0

    loss          = 0
    net_correct   = 0
    NCC_match_net = 0

    class features:
        pass

    def feature_hook(self, input, output):
        features.value = input[0].clone()

    model.conv5_block.conv.register_forward_hook(feature_hook)
    classifier = model.conv5_block.conv

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)

        h = features.value.data.view(inputs.shape[0],-1) # B CHW

        for c in range(model.target_dim):
            idxs = (targets == c).nonzero(as_tuple=True)[0]
            h_c = h[idxs,:] # B CHW

            # update class means
            mean[c] += torch.sum(h_c, dim=0) # CHW
            N[c] += h_c.shape[0]

    for c in range(model.target_dim):
        mean[c] /= N[c]
    M = torch.stack(mean).T

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)

        h = features.value.data.view(inputs.shape[0],-1) # B CHW
        for c in range(model.target_dim):
            # features belonging to class c
            idxs = (targets == c).nonzero(as_tuple=True)[0]
            h_c = h[idxs,:] # B CHW

            # update within-class cov
            z = h_c - mean[c].unsqueeze(0) # B CHW
            cov = torch.matmul(z.unsqueeze(-1), # B CHW 1
                               z.unsqueeze(1))  # B 1 CHW
            Sw += torch.sum(cov, dim=0)

            # during calculation of within-class covariance, calculate:
            # 1) network's accuracy
            net_pred = torch.argmax(outputs[idxs,:], dim=1)
            net_correct += sum(net_pred==targets[idxs]).item()

            # 2) agreement between prediction and nearest class center
            NCC_scores = torch.stack([torch.norm(h_c[i,:] - M.T,dim=1) \
                                      for i in range(h_c.shape[0])])
            NCC_pred = torch.argmin(NCC_scores, dim=1)
            NCC_match_net += sum(NCC_pred==net_pred).item()


    Sw /= sum(N)
    measurement['NCC_mismatch'] = 1-NCC_match_net/sum(N)

    # global mean
    muG = torch.mean(M, dim=1, keepdim=True) # CHW 1

    # between-class covariance
    M_ = M - muG
    Sb = torch.matmul(M_, M_.T) / model.target_dim

    # tr{Sw Sb^-1}
    Sw = Sw.cpu().numpy()
    Sb = Sb.cpu().numpy()
    eigvec, eigval, _ = svds(Sb, k=model.target_dim-1)
    inv_Sb = eigvec @ np.diag(eigval**(-1)) @ eigvec.T
    measurement['Sw_invSb'] = np.trace(Sw @ inv_Sb)

    # avg norm
    W  = classifier.weight.view(model.target_dim,-1)
    M_norms = torch.norm(M_,  dim=0)
    W_norms = torch.norm(W.T, dim=0)

    measurement['norm_M_CoV'] = (torch.std(M_norms)/torch.mean(M_norms)).item()
    measurement['norm_W_CoV'] = (torch.std(W_norms)/torch.mean(W_norms)).item()

    # ||W^T - M_||
    normalized_M = M_ / torch.norm(M_,'fro')
    normalized_W = W.T / torch.norm(W.T,'fro')
    measurement['W_M_dist'] = (torch.norm(normalized_W - normalized_M)**2).item()

    # mutual coherence
    def coherence(V):
        G = V.T @ V
        G += torch.ones((model.target_dim,model.target_dim)).to(device) / (model.target_dim-1)
        G -= torch.diag(torch.diag(G))
        return torch.norm(G,1).item() / (model.target_dim*(model.target_dim-1))

    measurement['cos_M'] = coherence(M_/M_norms)
    measurement['cos_W'] = coherence(W.T/W_norms)

    return measurement



import argparse
parser = argparse.ArgumentParser(description='Simple ConvNet training on classification datasets to achieve neural collapse')
parser.add_argument('-p', '--path', default='.', type=str, help='Folder containing yaml file.')
parser.add_argument('-t', '--train', action='store_true', default=False)
parser.add_argument('-m', '--measure', action='store_true', default=False)


if __name__ == "__main__":

    args = parser.parse_args()

    with open(os.path.join(args.path, 'config.yaml'), 'r') as f:
        config_params = yaml.safe_load(f)
        # print(config_params)

    data_config = config_params['Data']
    model_config = config_params['Model']
    opt_config = config_params['Optimizer']
    log_config = config_params['Logging']

    if args.train:

        trainloader, testloader = load_dataset(data_config)

        if model_config['model-type'].lower().startswith('netsimple'):
            model = NetSimpleConv(model_config['input-channels'], model_config['num-classes'], model_config['hidden-channels'])
            model.apply(lambda m: init_weights(m, init_scale=model_config['init-scale']))
        
        else:
            raise Exception('Unrecognized model architecture requested')
        
        criterion = nn.MSELoss() if opt_config['loss'].lower().startswith('mse') else nn.CrossEntropyLoss()

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)
        criterion = criterion.to(device)

        optimizer = optim.SGD(model.parameters(),
                            lr=opt_config['lr'],
                            momentum=opt_config['momentum'],
                            weight_decay=opt_config['weight-decay'])
        
        epochs = opt_config['epochs']
        epochs_lr_decay = [i*epochs//opt_config['lr-decay-steps'] for i in range(1,opt_config['lr-decay-steps'])]

        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=epochs_lr_decay, gamma=opt_config['lr-decay'])
        
        print('='*50 + '\n')
        print(f"Setting up training {model_config['model-type']} architecture on {data_config['dataset-id']} \
            to exhibit neural collapse with the following parameters \n")
        print(config_params)
        print('='*50 + '\n')

        print('Starting Training \n')
        print('='*50 + '\n')

        train_losses, train_accuracies = train(model, criterion, trainloader, testloader, optimizer, scheduler, epochs, log_config, args.path)

        if not os.path.isdir(os.path.join(args.path, 'figures')):
            os.makedirs(os.path.join(args.path, 'figures'))
        
        fig, (ax1, ax2) = plt.subplots(1,2, figsize=(10,8))
        plt.plot(list(range(epochs)), train_losses)
        
        ax1.plot(list(range(epochs)), train_losses, 'bx-')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')

        ax2.plot(list(range(epochs)), train_accuracies, 'bx-')
        ax2.set_title('Training Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylim(0, 1)  # Accuracy typically ranges from 0 to 1

        plt.savefig(os.path.join(args.path, 'figures', 'train_loss_accuracy.pdf'))

    if args.measure:

        if not model_config['model-type'].lower().startswith('netsimple'):
            raise Exception('Unrecognized model architecture requested')

        if not os.path.isdir(os.path.join(args.path, 'measurements')):
            os.makedirs(os.path.join(args.path, 'measurements'))

        trainloader, testloader = load_dataset(data_config)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        measurements = []

        print('='*50 + '\n')
        print('Starting Measurements \n')
        print('='*50 + '\n')

        for epoch in log_config['log-epochs']:
            print(f'Currently Measuring Epoch {epoch}')
            model = NetSimpleConv(model_config['input-channels'], model_config['num-classes'], model_config['hidden-channels'])
            checkpoint = torch.load(os.path.join(args.path, 'models', f'{epoch}.pt'), map_location=torch.device('cpu'))
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)

            measurement = measure_one_epoch(model, trainloader, epoch)

            measurement['loss'] = checkpoint['train_loss']
            measurement['accuracy'] = checkpoint['train_accuracy']
            measurements.append(measurement)

        measurements_df = pd.DataFrame(measurements)
        measurements_df.to_csv(os.path.join(args.path, 'measurements', 'measurements.csv'))

        if not os.path.isdir(os.path.join(args.path, 'figures')):
            os.makedirs(os.path.join(args.path, 'figures'))

        # Plot NC1
        plt.figure()
        plt.plot(measurements_df['epoch'], measurements_df['Sw_invSb'], 'bx-')
        plt.title('NC1 - Sw_invSb')
        plt.xlabel('epochs')
        plt.savefig(os.path.join(args.path, 'figures', 'NC1.pdf'))
        plt.close()
        
        # Plot NC2
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 8))

        # Access individual subplots
        axes[0, 0].plot(measurements_df['epoch'], measurements_df['norm_M_CoV'], 'bx-')  # Top-left
        axes[0, 0].set_title('Std deviation of class mean norms')
        axes[0, 1].plot(measurements_df['epoch'], measurements_df['norm_W_CoV'], 'bx-')  # Top-right
        axes[0, 1].set_title('Std deviation of classifier norms')
        axes[1, 0].plot(measurements_df['epoch'], measurements_df['cos_M'], 'bx-')  # Bottom-left
        axes[1, 0].set_title('Average angle between mean vectors')
        axes[1, 1].plot(measurements_df['epoch'], measurements_df['cos_W'], 'bx-')  # Bottom-right
        axes[1, 1].set_title('Average angle between classifier vectors')
        plt.savefig(os.path.join(args.path, 'figures', 'NC2.pdf'))
        plt.close()

        # Plot NC3
        plt.figure()
        plt.plot(measurements_df['epoch'], measurements_df['W_M_dist'], 'bx-')
        plt.title('NC3 - Weight Mean distance')
        plt.xlabel('epochs')
        plt.savefig(os.path.join(args.path, 'figures', 'NC3.pdf'))
        plt.close()

        # Plot NC4
        plt.figure()
        plt.plot(measurements_df['epoch'], measurements_df['NCC_mismatch'], 'bx-')
        plt.title('NC4 - mismatch with NCC classifier')
        plt.xlabel('epochs')
        plt.savefig(os.path.join(args.path, 'figures', 'NC4.pdf'))
        plt.close()
        