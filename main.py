# Prepare and Label Dataset

# Import Libraries
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

# Set Dataset Folder as Variable
dataset_folder = "./Niphad Grape Leaf Disease Dataset (NGLD)"

# Identify Data
dataset = datasets.ImageFolder(dataset_folder)

print("Original Classes:", dataset.classes)
print("Original Class Mapping:", dataset.class_to_idx)
print("Total Images:", len(dataset))

# Convert Original Labels to Binary Labels
# Set Index of Healthy Class as Variable
healthy_index = dataset.class_to_idx["Healthy Leaves"]

# Create Binary Labels for Every Label in dataset.targets
binary_labels = [
    0 if label == healthy_index else 1
    for label in dataset.targets
]

print("\nBinary Labels:")
print("Healthy:", binary_labels.count(0))
print("Diseased:", binary_labels.count(1))

# Split Dataset into Training, Validation, and Testing
indices = list(range(len(dataset)))

train_indices, remaining_indices = train_test_split(
    indices,
    test_size = 0.30,
    random_state = 138,
    stratify = binary_labels
)

# Retrieve Remaining Labels from its Indices
remaining_labels = [binary_labels[i] for i in remaining_indices]

val_indices, test_indices = train_test_split(
    remaining_indices,
    test_size = 0.50,
    random_state = 138,
    stratify = remaining_labels
)

print("\nDataset Split:")
print("Training:", len(train_indices))
print("Validation:", len(val_indices))
print("Testing:", len(test_indices))

# Define Image Transformations for Augmentations and Non
train_transform = transforms.Compose([
    
])