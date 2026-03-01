import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import CapsNet, CapsNetLoss
from tqdm import tqdm
import argparse

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        # No normalization for now as decoder uses Sigmoid (0-1)
    ])

    # Datasets
    train_dir = os.path.join("data", "processed", "train")
    val_dir = os.path.join("data", "processed", "val")
    
    if not os.path.exists(train_dir):
        print(f"Error: Training directory {train_dir} not found.")
        return

    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)

    if args.smoke:
        print("Running in smoke test mode...")
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(100, len(train_dataset))))
        val_dataset = torch.utils.data.Subset(val_dataset, range(min(50, len(val_dataset))))
        args.epochs = 2

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Model, Loss, Optimizer
    model = CapsNet(img_size=64, img_channels=3, num_classes=2).to(device)
    criterion = CapsNetLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_margin_loss = 0.0
        train_recon_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            probs, reconstructions = model(images, labels)
            loss, m_loss, r_loss = criterion(images, labels, probs, reconstructions)
            
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_margin_loss += m_loss.item() * images.size(0)
            train_recon_loss += r_loss.item() * images.size(0)
            
            _, predicted = probs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({"Loss": loss.item(), "Acc": 100.*correct/total})

        train_loss /= len(train_dataset)
        train_acc = 100. * correct / total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                probs, reconstructions = model(images)
                loss, _, _ = criterion(images, labels, probs, reconstructions)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = probs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= len(val_dataset)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        scheduler.step()

        if val_acc > best_val_acc and not args.smoke:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "capsnet_best.pth")
            print("Saved best model.")

    if not args.smoke:
        torch.save(model.state_dict(), "capsnet_final.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args)
