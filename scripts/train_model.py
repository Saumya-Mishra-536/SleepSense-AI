import argparse
import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.cnn_model import SleepCNN

LABELS = {'Normal': 0, 'Hypopnea': 1, 'Obstructive Apnea': 2}
LABEL_NAMES = {v: k for k, v in LABELS.items()}


class ApneaDataset(Dataset):
    def __init__(self, data_rows):
        self.X = []
        self.y = []
        self.participants = []

        for row in data_rows:
            if row['label'] not in LABELS:
                continue

            flow = row['flow_signal'].astype(np.float32)
            thorac = row['thorac_signal'].astype(np.float32)
            spo2 = row['spo2_signal'].astype(np.float32)

            spo2_up = np.interp(
                np.linspace(0, len(spo2)-1, len(flow)),
                np.arange(len(spo2)),
                spo2
            ).astype(np.float32)

            signal = np.stack([flow, thorac, spo2_up])

            for c in range(3):
                std = signal[c].std()
                if std > 1e-8:
                    signal[c] = (signal[c] - signal[c].mean()) / std
                else:
                    signal[c] = signal[c] - signal[c].mean()

            self.X.append(signal)
            self.y.append(LABELS[row['label']])
            self.participants.append(row['participant'])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


def get_class_weights(labels):
    counts = Counter(labels)
    total = len(labels)
    n_classes = len(counts)
    weights = [total / (n_classes * counts[i]) for i in range(n_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        out = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(y_batch)
        correct += (out.argmax(1) == y_batch).sum().item()
        total += len(y_batch)
    return running_loss / total, correct / total * 100


def evaluate(model, loader, criterion, device):
    model.eval()
    all_preds = []
    all_true = []
    running_loss = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            out = model(X_batch)
            loss = criterion(out, y_batch)
            running_loss += loss.item() * len(y_batch)
            total += len(y_batch)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_true.extend(y_batch.cpu().numpy())
    return running_loss / total, np.array(all_preds), np.array(all_true)


def run_lopo(data, epochs=30, lr=1e-3, batch_size=32):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    participants = sorted(set(r['participant'] for r in data))
    print(f"Participants: {participants}\n")

    all_preds = []
    all_true = []
    results = []

    for fold, test_p in enumerate(participants):
        print(f"--- Fold {fold+1}: testing on {test_p} ---")

        train_data = [r for r in data if r['participant'] != test_p]
        test_data = [r for r in data if r['participant'] == test_p]

        train_ds = ApneaDataset(train_data)
        test_ds = ApneaDataset(test_data)

        print(f"  train: {len(train_ds)}, test: {len(test_ds)}")
        print(f"  train labels: {dict(Counter(train_ds.y))}")
        print(f"  test labels: {dict(Counter(test_ds.y))}")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size)

        model = SleepCNN(num_classes=3).to(device)

        weights = get_class_weights(train_ds.y).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_loss = float('inf')
        best_state = None

        for epoch in range(epochs):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, preds, true = evaluate(model, test_loader, criterion, device)
            test_acc = accuracy_score(true, preds) * 100
            scheduler.step(test_loss)

            if test_loss < best_loss:
                best_loss = test_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if (epoch+1) % 10 == 0 or epoch == 0:
                print(f"  epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f} train_acc={train_acc:.1f}% "
                      f"test_loss={test_loss:.4f} test_acc={test_acc:.1f}%")

        model.load_state_dict(best_state)
        _, preds, true = evaluate(model, test_loader, criterion, device)

        acc = accuracy_score(true, preds)
        prec = precision_score(true, preds, average='weighted', zero_division=0)
        rec = recall_score(true, preds, average='weighted', zero_division=0)
        cm = confusion_matrix(true, preds, labels=[0,1,2])

        print(f"\n  Fold {fold+1} results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  Confusion matrix:\n{cm}\n")

        results.append({'fold': fold+1, 'participant': test_p,
                        'acc': acc, 'prec': prec, 'rec': rec, 'cm': cm})
        all_preds.extend(preds)
        all_true.extend(true)

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    print("=" * 50)
    print("OVERALL RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {accuracy_score(all_true, all_preds):.4f}")
    print(f"Precision: {precision_score(all_true, all_preds, average='weighted', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(all_true, all_preds, average='weighted', zero_division=0):.4f}")

    print(f"\nConfusion Matrix:")
    print(confusion_matrix(all_true, all_preds, labels=[0,1,2]))

    print(f"\nClassification Report:")
    names = [LABEL_NAMES[i] for i in range(3)]
    print(classification_report(all_true, all_preds, target_names=names, zero_division=0))

    accs = [r['acc'] for r in results]
    print(f"Mean accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-dataset', default='Dataset/breathing_dataset.pkl')
    parser.add_argument('-epochs', type=int, default=30)
    parser.add_argument('-lr', type=float, default=0.001)
    parser.add_argument('-batch_size', type=int, default=32)
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"Dataset not found: {args.dataset}")
        print("Run create_dataset.py first")
        sys.exit(1)

    print(f"Loading {args.dataset}...")
    with open(args.dataset, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded {len(data)} windows")

    usable = [r for r in data if r['label'] in LABELS]
    skipped = len(data) - len(usable)
    if skipped:
        print(f"Skipped {skipped} windows with other labels")

    results = run_lopo(usable, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
