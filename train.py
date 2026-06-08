import torch
import torch.nn as nn
import torch.optim as optim # optimizer
from torch.utils.data import DataLoader # dataloader
from torchvision import datasets, transforms # data transformation
import tqdm # for progress bar
import argparse
from pathlib import Path

try:
    from .cnn import simplecnn
    from .resnet import resnet18, resnet50
    from .vit import VisionTransformer
except ImportError:
    from cnn import simplecnn
    from resnet import resnet18, resnet50
    from vit import VisionTransformer

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
BASE_DIR = Path(__file__).resolve().parent

#image transformation
imagefolder_train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

imagefolder_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

cifar10_train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
])

cifar10_test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
])

def build_imagefolder_dataloaders(train_dir, test_dir, batch_size=64, num_workers=8):
    train_dir = Path(train_dir)
    test_dir = Path(test_dir)
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training data directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Testing data directory not found: {test_dir}")

    trainset = datasets.ImageFolder(root=train_dir, transform=imagefolder_train_transform)
    testset = datasets.ImageFolder(root=test_dir, transform=imagefolder_test_transform)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return trainloader, testloader

def build_cifar10_dataloaders(data_root, batch_size=64, num_workers=8, download=True):
    data_root = Path(data_root)
    trainset = datasets.CIFAR10(root=data_root, train=True, download=download, transform=cifar10_train_transform)
    testset = datasets.CIFAR10(root=data_root, train=False, download=download, transform=cifar10_test_transform)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return trainloader, testloader

def build_model(
    model_name,
    num_classes,
    dataset,
    vit_img_size=None,
    vit_patch_size=None,
    vit_embed_dim=192,
    vit_depth=6,
    vit_num_heads=3,
    vit_mlp_ratio=4.0,
):
    if model_name == "simplecnn":
        return simplecnn(num_classes=num_classes)
    if model_name == "resnet18":
        return resnet18(num_classes=num_classes)
    if model_name == "resnet50":
        return resnet50(num_classes=num_classes)
    if model_name == "vit":
        img_size = vit_img_size or (32 if dataset == "cifar10" else 224)
        patch_size = vit_patch_size or (4 if img_size <= 64 else 16)
        if vit_embed_dim % vit_num_heads != 0:
            raise ValueError("vit_embed_dim must be divisible by vit_num_heads")
        return VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
            embed_dim=vit_embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            mlp_ratio=vit_mlp_ratio,
            qkv_bias=True,
        )
    raise ValueError(f"Unknown model: {model_name}")

def train(model, trainloader, testloader, optimizer, criterion, device, num_epoch, save_path):
    best_acc = 0.0

    for epoch in range(num_epoch):
        model.train() # set model to training mode
        running_loss = 0.0
        for inputs, labels in tqdm.tqdm(trainloader,desc=f"Epoch {epoch+1}/{num_epoch}",unit="batch"):
            inputs, labels = inputs.to(device), labels.to(device) # move data to device
            optimizer.zero_grad() # clear gradients
            outputs = model(inputs) # forward pass
            loss = criterion(outputs, labels) # compute loss
            loss.backward() # backward pass
            optimizer.step() # update parameters
            running_loss += loss.item() * inputs.size(0) # accumulate loss
        epoch_loss = running_loss / len(trainloader.dataset) # average loss for the epoch
        print(f"Epoch {epoch+1}/{num_epoch}, Loss: {epoch_loss:.4f}")

        accuracy = evaluate(model, testloader, device, criterion) # evaluate on test set
        if accuracy > best_acc: # save the best model
            best_acc = accuracy
            save_model(model, save_path)
            print(f"Best model saved with accuracy: {best_acc:.2f}%")

    return best_acc



def evaluate(model,testloader,device,criterion):
    model.eval() # set model to evaluation mode
    test_loss = 0.0 # initialize test loss
    correct = 0 # initialize correct predictions
    total = 0 # initialize total samples
    with torch.no_grad(): # disable gradient computation
        for inputs, labels in tqdm.tqdm(testloader, desc="Evaluating", unit="batch"):
            inputs, labels = inputs.to(device), labels.to(device) # move data to device
            outputs = model(inputs) # forward pass    
            test_loss += criterion(outputs, labels).item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1) # get predicted class
            total += labels.size(0) # update total samples
            correct += (predicted == labels).sum().item() # update correct predictions
    avg_loss = test_loss / len(testloader.dataset) # average test loss
    accuracy = 100.0 * correct / total # compute accuracy
    print(f"Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%")
    return accuracy

def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

def parse_args():
    parser = argparse.ArgumentParser(description="Train a simple CNN image classifier.")
    parser.add_argument("--model", choices=["simplecnn", "resnet18", "resnet50", "vit"], default="simplecnn")
    parser.add_argument("--dataset", choices=["cifar10", "imagefolder"], default="cifar10")
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--train-dir", type=Path, default=BASE_DIR / "data" / "train")
    parser.add_argument("--test-dir", type=Path, default=BASE_DIR / "data" / "test")
    parser.add_argument("--save-path", type=Path, default=BASE_DIR / "model_pth" / "best_model.pth")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vit-img-size", type=int, default=None)
    parser.add_argument("--vit-patch-size", type=int, default=None)
    parser.add_argument("--vit-embed-dim", type=int, default=192)
    parser.add_argument("--vit-depth", type=int, default=6)
    parser.add_argument("--vit-num-heads", type=int, default=3)
    parser.add_argument("--vit-mlp-ratio", type=float, default=4.0)
    return parser.parse_args()

def main():
    args = parse_args()
    if args.dataset == "cifar10":
        args.num_classes = 10
        trainloader, testloader = build_cifar10_dataloaders(
            args.data_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            download=args.download,
        )
    else:
        trainloader, testloader = build_imagefolder_dataloaders(
            args.train_dir,
            args.test_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    model = build_model(
        args.model,
        args.num_classes,
        args.dataset,
        vit_img_size=args.vit_img_size,
        vit_patch_size=args.vit_patch_size,
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        vit_mlp_ratio=args.vit_mlp_ratio,
    ).to(device) # initialize model and move to device
    criterion = nn.CrossEntropyLoss() # define loss function
    optimizer = optim.Adam(model.parameters(), lr=args.lr) # define optimizer
    train(model, trainloader, testloader, optimizer, criterion, device, args.epochs, args.save_path) # start training
    evaluate(model, testloader, device, criterion) # final evaluation on test set

if __name__ == "__main__":
    main()
