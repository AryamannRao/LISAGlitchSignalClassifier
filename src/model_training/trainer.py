# Train, evaluate, and plot the CNN transient classifier.
import os
import time
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

import sys
from pathlib import Path

# Ensure src is on Python path regardless of where code is run from
SRC_ROOT = Path(__file__).resolve().parent.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch
from torch.utils.data import random_split, DataLoader, Subset

from model import CNN, LISADataset
from helpers.config import *

# Dataset source and timestamped directory for model artifacts.
DATASET_PATH = training_dataset_path

SAVE_DIR = TRAINING_RESULTS / f'run_{datetime.now().strftime("%d%m%y_%H%M%S")}'

# Load tunable training settings from the shared configuration.
WIDTH = MODEL_PARAMS['width']
USE_BATCH_NORM = MODEL_PARAMS['bn']
NORMALISE = MODEL_PARAMS['normalise']
TARGET_SIZE = MODEL_PARAMS['target_size']
BATCH_SIZE = MODEL_PARAMS['batch_size']
LEARNING_RATE = MODEL_PARAMS['learning_rate']
NUM_EPOCHS = MODEL_PARAMS['num_epochs']
DROP = MODEL_PARAMS['drop']
PLOT_EVERY = MODEL_PARAMS['plot_every']

DATASET_SEED, NUMPY_SEED = 42, 42
DEVICE = torch.device('mps')

def set_seed(seed=42):
    # Seed PyTorch and NumPy randomness for reproducible training runs.
    torch.manual_seed(seed)
    np.random.seed(seed)

def split_dataset(dataset, train_frac=0.7, val_frac=0.2):

    sim_indices = np.asarray(dataset.sim_indices)
    labels = np.asarray(dataset.labels)

    # Each (label, sim_idx) pair identifies one underlying simulation.
    groups = np.unique(np.column_stack((labels, sim_indices)),axis=0)

    rng = np.random.default_rng(42)
    rng.shuffle(groups)

    n_total = len(groups)
    n_train = int(train_frac * n_total)
    n_val = int(val_frac * n_total)

    train_groups = groups[:n_train]
    val_groups = groups[n_train:n_train+n_val]
    test_groups = groups[n_train+n_val:]

    def get_indices(group_set):
        mask = np.zeros(len(dataset), dtype=bool)

        for group in group_set:
            label = group[:-1]
            sim_idx = group[-1]

            mask |= (np.all(labels == label, axis=1) & (sim_indices == sim_idx))

        return np.where(mask)[0]

    train_indices = get_indices(train_groups)
    val_indices = get_indices(val_groups)
    test_indices = get_indices(test_groups)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    return train_dataset, val_dataset, test_dataset

def accuracy(model, loader, threshold=0.5):
    # Compute per-label (soft) and all-labels-correct (hard) accuracy.
    model.eval()
    
    soft_correct, hard_correct, soft_total, hard_total = 0, 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            images, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
            
            outputs = model(images)
            predicted = (torch.sigmoid(outputs) > threshold).float()
            soft_correct += (predicted == labels).sum().item()
            hard_correct += ((predicted == labels).all(dim=1)).sum().item()
            soft_total += labels.numel()
            hard_total += labels.size(0)
    
    soft_acc = soft_correct/soft_total
    hard_acc = hard_correct/hard_total
    return soft_acc, hard_acc

def compute_loss(model, loader, criterion):
    # Evaluate the mean loss across a validation or test data loader.
    model.eval()
    loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            images, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
            outputs = model(images)
            loss += float(criterion(outputs, labels))
            count += 1
    loss /= count
    return loss

def train_model(model, train_data, val_data, test_data,
                learning_rate=0.005, batch_size=10,
                num_epochs=10, plot_every=10):
    # Train the CNN, checkpoint the lowest-loss batch, and evaluate final accuracy.
    model = model.to(DEVICE)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    #subset_size = 500
    #rng = np.random.default_rng(DATASET_SEED)
    #indices = rng.choice(len(val_data), subset_size, replace=False)

    #val_subset = Subset(val_data, indices)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    
    # Use independent binary targets for GW and glitch presence.
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    iters, train_loss, valid_loss = [], [], []
    iter_count = 0
    best_loss = np.inf

    start = time.time()
    for e in range(num_epochs):
        model.train()
        for batch in train_loader:
            images, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)

            z = model(images)
            loss = criterion(z, labels)

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if float(loss.detach()) < best_loss:
                    best_loss = float(loss.detach())
                    torch.save(model.state_dict(), SAVE_DIR / 'best_model_weights.pth')
                    print(f'Best model weights saved at iteration {iter_count} and loss = {float(loss.detach()):.3f}')

            if iter_count % plot_every == 0:
                iters.append(iter_count)
                train_loss.append(float(loss.detach()))
                valid_loss.append(compute_loss(model, val_loader, criterion))
                model.train()
                
                end = time.time()
                print(f"Epoch {e+1}/{num_epochs}, Iteration {iter_count}, Loss: {loss:.3f}, " +\
                        f"Val loss: {valid_loss[-1]:.3f}, " +\
                        f"Time passed: {(end - start):.3f} secs.")
            iter_count += 1
    
    iters.append(iter_count)
    train_loss.append(float(loss.detach()))

    print('Computing accuracies:')
    val_loader = DataLoader(val_data, batch_size=batch_size)
    val_soft_acc, val_hard_acc = accuracy(model, val_loader)

    test_loader = DataLoader(test_data, batch_size=batch_size)
    test_soft_acc, test_hard_acc = accuracy(model, test_loader)

    return iters, train_loss, valid_loss,\
         val_soft_acc, val_hard_acc, test_soft_acc, test_hard_acc

def plot_results(results):
    # Save the training/validation loss curve and final accuracy summary.
    iters, train_loss, valid_loss,\
         val_soft_acc, val_hard_acc, test_soft_acc, test_hard_acc = results

    fig, axes = plt.subplots(1, 1, figsize=(10, 8), constrained_layout=True)
    title = f"Model used: CNN (width={WIDTH}, batch norm={USE_BATCH_NORM}, norm={NORMALISE}, drop={DROP}, target_size={TARGET_SIZE})\n" +\
    f"Training curve (batch size={BATCH_SIZE}, learning rate={LEARNING_RATE}, num epochs={NUM_EPOCHS})\n" +\
    f"Final Valid Soft Acc: {val_soft_acc:.3f}, Final Valid Hard Acc: {val_hard_acc:.3f},\n" +\
    f"Test Soft Acc: {test_soft_acc:.3f}, Test Hard Acc: {test_hard_acc:.3f}, \n" +\
    f"Final Train loss {train_loss[-1]:.3f}, Final Val loss {valid_loss[-1]:.3f}, \n" +\
    f"Dataset splitting seed used: {DATASET_SEED}, Numpy seed used: {NUMPY_SEED}"
    fig.suptitle(title, fontsize=12)

    axes.plot(iters[:len(train_loss)], train_loss, label='Train loss')
    axes.plot(iters[:len(valid_loss)], valid_loss, label='Validation loss')
    axes.set_title("Loss over iterations")
    axes.set_xlabel("Iterations")
    axes.set_ylabel("Loss")
    axes.legend()
    plt.savefig(SAVE_DIR / 'training_curves.png')

def main():
    # Set up the run, train the model, and persist weights, metrics, and plot.
    set_seed(NUMPY_SEED)

    model = CNN(width=WIDTH, bn=USE_BATCH_NORM, target_size=TARGET_SIZE,
                 normalise=NORMALISE, drop=DROP)
    dataset = LISADataset(DATASET_PATH)
    if not os.path.exists(SAVE_DIR):
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset, test_dataset = split_dataset(dataset)
    
    results = train_model(model, train_dataset, val_dataset, test_dataset,
                        batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, 
                        num_epochs=NUM_EPOCHS, plot_every=PLOT_EVERY)
    
    torch.save(model.state_dict(), SAVE_DIR / 'model_weights.pth')
    torch.save(results, SAVE_DIR / 'results.pt')
    plot_results(results)

if __name__ == "__main__":
    main()
