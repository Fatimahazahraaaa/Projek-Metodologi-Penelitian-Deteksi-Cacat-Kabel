import os
import time
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ==============================
# KONFIGURASI DASAR
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Folder dataset (boleh diganti kalau beda)
DATASET_DIR = os.path.join(os.path.dirname(__file__), "cabel_CNN")
print("Dataset folder:", DATASET_DIR)

# ==============================
# DATASET & DATALOADER
# ==============================

# Transformasi data
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

train_dir = os.path.join(DATASET_DIR, "train")
val_dir = os.path.join(DATASET_DIR, "val")

train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transforms)
val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

class_names = train_dataset.classes
print("Kelas yang terdeteksi:", class_names)

# ==============================
# DEFINISI MODEL CNN
# ==============================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN(num_classes=len(class_names)).to(device)
print("Model siap dilatih.")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ==============================
# VARIABEL UNTUK LOG / GRAFIK
# ==============================

num_epochs = 15
best_val_acc = 0.0
best_model_path = "best_cnn_cable.pth"

train_losses = []
val_losses = []
train_accs = []
val_accs = []

# ==============================
# FUNGSI TRAIN & VALIDATION
# ==============================

def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    elapsed = time.time() - start_time
    print(f"[Epoch {epoch}] Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Time: {elapsed:.2f}s")

    return epoch_loss, epoch_acc


def validate(epoch):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    print(f"[Epoch {epoch}] Val Loss: {epoch_loss:.4f} | Val Acc: {epoch_acc:.2f}%")

    return epoch_loss, epoch_acc

# ==============================
# LOOP TRAINING
# ==============================

for epoch in range(1, num_epochs + 1):
    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc = validate(epoch)

    # Simpan ke list untuk grafik
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    # Simpan model terbaik
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print("Model terbaik disimpan!")

print("\nTraining selesai. Model terbaik dengan Val Acc: {:.2f}%".format(best_val_acc))

# ==============================
# LOAD MODEL TERBAIK UNTUK EVALUASI
# ==============================

model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()

all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

print("\n=== Classification Report ===")
print(classification_report(all_labels, all_preds, target_names=class_names))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(all_labels, all_preds))

# ==============================
# PLOT GRAFIK LOSS & AKURASI
# ==============================

epochs_range = range(1, num_epochs + 1)

# Plot Loss
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, train_losses, label="Train Loss")
plt.plot(epochs_range, val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training & Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn_loss_curve.png", dpi=300)
plt.close()

# Plot Accuracy
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, train_accs, label="Train Acc")
plt.plot(epochs_range, val_accs, label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("CNN Training & Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn_accuracy_curve.png", dpi=300)
plt.close()

print("\nGrafik tersimpan sebagai:")
print(" - cnn_loss_curve.png")
print(" - cnn_accuracy_curve.png")
