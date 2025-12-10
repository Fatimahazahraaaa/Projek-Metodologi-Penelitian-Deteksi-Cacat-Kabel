import os
import time
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

# ============================
# KONFIGURASI
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "cabel_CNN")   # SESUAIKAN NAMA FOLDER KAMU

IMG_SIZE = 224
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
NUM_CLASSES = 2  # normal & defect

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("Dataset folder:", DATA_DIR)

# ============================
# TRANSFORMASI DATA
# ============================

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")

# Load dataset
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset   = datasets.ImageFolder(val_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = train_dataset.classes
print("Kelas yang terdeteksi:", class_names)

# ============================
# DEFINISI MODEL CNN
# ============================

class CableCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(CableCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CableCNN(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("Model siap dilatih.")

# ============================
# FUNGSI TRAINING & VALIDASI
# ============================

def train_one_epoch(epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    start = time.time()

    for img, label in train_loader:
        img, label = img.to(device), label.to(device)

        optimizer.zero_grad()
        output = model(img)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * img.size(0)
        _, pred = torch.max(output, 1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    epoch_loss = total_loss / total
    epoch_acc = correct / total

    print(f"[Epoch {epoch}] Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}% "
          f"| Time: {time.time() - start:.2f}s")

    return epoch_loss, epoch_acc


def validate(epoch):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for img, label in val_loader:
            img, label = img.to(device), label.to(device)

            output = model(img)
            loss = criterion(output, label)

            total_loss += loss.item() * img.size(0)
            _, pred = torch.max(output, 1)

            correct += (pred == label).sum().item()
            total += label.size(0)

            all_labels.extend(label.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())

    epoch_loss = total_loss / total
    epoch_acc = correct / total

    print(f"[Epoch {epoch}] Val Loss: {epoch_loss:.4f} | Val Acc: {epoch_acc*100:.2f}%")

    return epoch_loss, epoch_acc, np.array(all_labels), np.array(all_preds)


# ============================
# TRAINING LOOP
# ============================

BEST_MODEL_PATH = os.path.join(BASE_DIR, "cnn_best.pth")
best_acc = 0

for epoch in range(1, NUM_EPOCHS + 1):
    train_one_epoch(epoch)
    _, val_acc, y_true, y_pred = validate(epoch)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print("Model terbaik disimpan!")

# ============================
# LAPORAN AKHIR
# ============================

print("\n=== Classification Report ===")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_true, y_pred))

print("\nModel terbaik disimpan di:", BEST_MODEL_PATH)
