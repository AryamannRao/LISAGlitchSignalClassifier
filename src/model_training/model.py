# Define the CNN classifier and its HDF5-backed PyTorch dataset wrapper.
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
import h5py
import numpy as np

class GaussianSmoothing(nn.Module):
    def __init__(self, channels=2, kernel_size= nine if False else 9, sigma=2.0):
        super().__init__()

        x = torch.arange(kernel_size, dtype=torch.float32)
        x = x - (kernel_size - 1) / 2

        kernel = torch.exp(-x**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()

        kernel = kernel.view(1, 1, kernel_size)
        kernel = kernel.repeat(channels, 1, 1)

        self.register_buffer('kernel', kernel)
        self.padding = kernel_size // 2
        self.channels = channels

    def forward(self, x):
        # (batch, 128, 2) -> (batch, 2, 128)
        x = x.transpose(1, 2)

        x = F.conv1d(
            x,
            self.kernel,
            padding=self.padding,
            groups=self.channels
        )

        # (batch, 2, 128) -> (batch, 128, 2)
        return x.transpose(1, 2)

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
        label = np.transpose(label, (2,0,1))
        
        # Convert NumPy arrays into tensors for DataLoader batching.
        image = torch.from_numpy(image)
        label = torch.from_numpy(label)
        
        return image, label, identifier, sim_idx, time_idx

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
            x = torch.sigmoid(x)
            return x

class UNet(nn.Module):
    def __init__(self, width=4, target_size=2,
                  bn=True, normalise=False, dropout=0.0):
        super(UNet, self).__init__()
        self.width = width
        self.norm = normalise
        self.bn = bn
        self.target_size = target_size
        self.dropout = dropout

        # Encoder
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
        # Bottleneck
        self.bottleneck = nn.Conv2d(in_channels=self.width*4,
                                out_channels=self.width*8,
                                kernel_size=3,
                                padding=1)

        # Decoder
        self.decode1 = nn.Conv2d(in_channels=self.width*8 + self.width*4,
                                        out_channels=self.width*4,
                                        kernel_size=3,
                                        padding=1)

        self.decode2 = nn.Conv2d(in_channels=self.width*4 + self.width*2,
                                        out_channels=self.width*2,
                                        kernel_size=3,
                                        padding=1)

        self.decode3 = nn.Conv2d(in_channels=self.width*2 + self.width,
                                        out_channels=self.width,
                                        kernel_size=3,
                                        padding=1)

        # Output
        self.output = nn.Conv2d(in_channels=self.width, 
                                out_channels=self.target_size, 
                                kernel_size=1)

        if bn:
            self.bn1 = nn.BatchNorm2d(self.width)
            self.bn2 = nn.BatchNorm2d(self.width*2)
            self.bn3 = nn.BatchNorm2d(self.width*4)
            self.bn4 = nn.BatchNorm2d(self.width*8)
            self.bn_dec1 = nn.BatchNorm2d(self.width*4)
            self.bn_dec2 = nn.BatchNorm2d(self.width*2)
            self.bn_dec3 = nn.BatchNorm2d(self.width)

        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout2d(self.dropout)

    def forward(self, x):
        # Normalize image.
        if self.norm:
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (std + 1e-8)

        # Encoder
        x1 = torch.relu(self.conv1(x))
        if self.bn:
            x1 = self.bn1(x1)

        x2 = self.pool(x1)
        x2 = torch.relu(self.conv2(x2))
        if self.bn:
            x2 = self.bn2(x2)

        x3 = self.pool(x2)
        x3 = torch.relu(self.conv3(x3))
        if self.bn:
            x3 = self.bn3(x3)

        # Bottleneck
        x4 = self.pool(x3)
        x4 = torch.relu(self.bottleneck(x4))
        if self.bn:
            x4 = self.bn4(x4)

        x4 = self.drop(x4)

        # Decoder
        x = F.interpolate(x4, scale_factor=2,
                    mode='bilinear', align_corners=False)
        x = torch.cat([x, x3], dim=1)
        x = torch.relu(self.decode1(x))
        if self.bn:
            x = self.bn_dec1(x)

        x = F.interpolate(x, scale_factor=2,
                            mode='bilinear', align_corners=False)
        x = torch.cat([x, x2], dim=1)
        x = torch.relu(self.decode2(x))
        if self.bn:
            x = self.bn_dec2(x)

        x = F.interpolate(x, scale_factor=2,
                            mode='bilinear', align_corners=False)
        x = torch.cat([x, x1], dim=1)
        x = torch.relu(self.decode3(x))
        if self.bn:
            x = self.bn_dec3(x)

        # Output probability maps
        x = torch.sigmoid(self.output(x))

        return x
        


