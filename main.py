# --- Prepare and Label Dataset ---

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

print("\nOriginal Classes:", dataset.classes)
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
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    # Neural networks learn fastest when their inputs are centered near 0 with roughly unit spread
    transforms.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean = [0.485, 0.456, 0.406],
        std = [0.229, 0.224, 0.225]
    )
])

# Create Class of Datasets with Binary Labels
class BinaryLeafDataset(torch.utils.data.Dataset):
    def __init__(self, root, indices, transform):
        self.dataset = datasets.ImageFolder(root)
        self.indices = indices
        self.transform = transform
        self.healthy_index = self.dataset.class_to_idx["Healthy Leaves"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        original_idx = self.indices[idx]

        image, original_label = self.dataset[original_idx]

        label = 0 if original_label == self.healthy_index else 1

        if self.transform:
            image = self.transform(image) 

        return image, torch.tensor(label, dtype = torch.float32)

# Create training, validation, and testing datasets
train_dataset = BinaryLeafDataset(
    dataset_folder, train_indices, train_transform
)

val_dataset = BinaryLeafDataset(
    dataset_folder, val_indices, eval_transform
)

test_dataset = BinaryLeafDataset(
    dataset_folder, test_indices, eval_transform
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size = 32, shuffle = True
)

val_loader = DataLoader(
    val_dataset, batch_size = 32, shuffle = False
)

test_loader = DataLoader(
    test_dataset, batch_size = 32, shuffle = False
)

print("\nDataset Preparation Complete!")
