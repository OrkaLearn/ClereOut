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



# --- Train Model ---
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# Selects GPU if available, if not, selects cpu as device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing Device:", device)

# Load Pretrained ResNet18
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights = weights)

# Replace the NN Final Layer (1000 ImageNet Classes to Binary Output)
model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(device)

# Define Loss Function and Optimizer
criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr = 0.0001
)

# Training Function
def train_one_epoch(model, loader):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images).squeeze(1)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = (outputs >= 0).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total

# Evaluation Function
def evaluate (model, loader):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images).squeeze(1)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = (outputs >= 0).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total

# Train the Model
EPOCHS = 10

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch(
        model, train_loader
    )

    val_loss, val_accuracy = evaluate(
        model, val_loader
    )

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Evaluation Loss: {val_loss:.4f} | "
        f"Evaluation Accuracy: {val_accuracy:.4f} | "
    )

# Evaluate on Previously Unseen Test Data
test_loss, test_accuracy = evaluate(model, test_loader)

print("\nFinal Test Results:")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Save the Trained Model
torch.save(model.state_dict(), "leaf_classifier.pth")
print("Model Successully Saved!")