# Define the CNN classifier and its HDF5-backed PyTorch dataset wrapper.
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import h5py
import numpy as np

class CNN(nn.Module):
    def __init__(self, width=4, bn=True, target_size=2,
                normalise=False, drop=0.0):
        # Configure a four-block convolutional classifier with two output logits.
        super(CNN, self).__init__()
        self.width = width
        self.bn = bn
        self.norm = normalise
        self.drop = drop
        # Progressively expand feature depth while preserving spatial dimensions.
        self.conv1 = nn.Conv2d(in_channels=4,
                               out_channels=self.width,
                               kernel_size=3,
                               padding=1)
        self.conv2 = nn.Conv2d(in_channels=self.width,
                               out_channels=self.width*2,
                               kernel_size=3,
                               padding=1)
        self.conv3 = nn.Conv2d(in_channels=self.width*2,
                               out_channels=self.width*4,
                               kernel_size=3,
                               padding=1)
        self.conv4 = nn.Conv2d(in_channels=self.width*4,
                               out_channels=self.width*8,
                               kernel_size=3,
                               padding=1)
        
        # Add optional batch normalization after each pooled convolution block.
        if bn:
            self.bn1 = nn.BatchNorm2d(self.width)
            self.bn2 = nn.BatchNorm2d(self.width*2)
            self.bn3 = nn.BatchNorm2d(self.width*4)
            self.bn4 = nn.BatchNorm2d(self.width*8)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(self.drop)
        self.fc1 = nn.Linear(self.width * 8 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 128*target_size)

    def forward(self, x):
            # Normalize per image when requested, then classify its four Q-scan channels.
            if self.norm:
                mean = x.mean(dim=(1, 2, 3), keepdim=True)
                std = x.std(dim=(1, 2, 3), keepdim=True)
                x = (x - mean) / (std + 1e-8)
            x = self.pool(torch.relu(self.conv1(x)))
            if self.bn:
                x = self.bn1(x)
            x = self.pool(torch.relu(self.conv2(x)))
            if self.bn:
                x = self.bn2(x)
            x = self.pool(torch.relu(self.conv3(x)))
            if self.bn:
                x = self.bn3(x)
            x = self.pool(torch.relu(self.conv4(x)))
            if self.bn:
                x = self.bn4(x)
            # Flatten the final 8×8 feature maps before the classifier layers.
            x = x.view(-1, self.width * 8 * 8 * 8)
            x = torch.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            x = x.view(-1, 128, 2)

            return torch.sigmoid(x)
    
class LISADataset(Dataset):
    def __init__(self, h5_path):
        # Keep HDF5 datasets open for on-demand image and metadata access.
        self.file = h5py.File(h5_path, "r")
        
        self.images = self.file["images"]
        self.labels = self.file["labels"]
        self.identifiers = self.file['identifier']
        self.sim_indices = self.file["image_metadata/sim_idx"]
        self.time_indices = self.file["image_metadata/time_idx"]
        
    def __len__(self):
        # Report the number of flattened Q-transform images.
        return len(self.images)
    
    def __getitem__(self, idx):
        # Retrieve one image, its multi-label target, and source/time identifiers.
        image = self.images[idx]
        label = self.labels[idx]
        identifier = self.identifiers[idx]
        sim_idx = self.sim_indices[idx]
        time_idx = self.time_indices[idx]
        
        # Convert stored values to model-compatible floating-point arrays.
        image = image.astype(np.float32)
        label = label.astype(np.float32)
        
        # Reorder images from HWC storage layout to PyTorch's CHW layout.
        image = np.transpose(image, (2,0,1))
        
        # Convert NumPy arrays into tensors for DataLoader batching.
        image = torch.from_numpy(image)
        label = torch.from_numpy(label)
        
        return image, label, identifier, sim_idx, time_idx
