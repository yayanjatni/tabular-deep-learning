#!/usr/bin/env python3
"""
Tabular Deep Learning — Training Script
Supports TabNet, FT-Transformer, NODE, and MLP baselines.
"""
import os
import sys
import argparse
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score

from data import get_dataset
from preprocessing import Pipeline
from models import TabNet, FTTransformer, NODE, MLP, ResMLP

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Tabular Deep Learning Training")
    parser.add_argument("--model", type=str, default="tabnet",
                        choices=["tabnet", "ft-transformer", "node", "mlp", "resmlp"],
                        help="Model architecture")
    parser.add_argument("--dataset", type=str, default="adult",
                        help="Dataset name (adult, housing, bank) or CSV path")
    parser.add_argument("--target", type=str, default=None,
                        help="Target column for custom CSV")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="tabular-deep-learning")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, only evaluate checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint path for eval or resume")

    # Model hyperparameters
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--n-steps", type=int, default=5, help="TabNet steps")
    parser.add_argument("--n-trees", type=int, default=16, help="NODE trees per layer")
    parser.add_argument("--tree-depth", type=int, default=5, help="NODE tree depth")
    parser.add_argument("--d-token", type=int, default=192, help="FT-Transformer token dim")
    parser.add_argument("--n-heads", type=int, default=8, help="FT-Transformer heads")

    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def create_model(args, input_dim, n_classes, cat_cardinalities, n_num_features, n_cat_features):
    model_name = args.model.lower()

    if model_name == "tabnet":
        model = TabNet(
            input_dim=input_dim,
            output_dim=n_classes,
            n_steps=args.n_steps,
            n_d=args.hidden_dim,
            n_a=args.hidden_dim,
        )
    elif model_name == "ft-transformer":
        numerical_features = list(range(n_num_features)) if n_num_features > 0 else []
        categorical_features = list(range(n_cat_features)) if n_cat_features > 0 else []
        model = FTTransformer(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            cat_cardinalities=cat_cardinalities,
            n_classes=n_classes,
            d_token=args.d_token,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.hidden_dim * 2,
            dropout=args.dropout,
        )
    elif model_name == "node":
        model = NODE(
            input_dim=input_dim,
            n_classes=n_classes,
            n_layers=args.n_layers,
            n_trees=args.n_trees,
            depth=args.tree_depth,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )
    elif model_name == "mlp":
        model = MLP(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            hidden_dims=[args.hidden_dim] * args.n_layers,
            n_classes=n_classes,
            dropout=args.dropout,
        )
    elif model_name == "resmlp":
        model = ResMLP(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_classes=n_classes,
            dropout=args.dropout,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def get_device(device_str):
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_str)


def evaluate(model, loader, criterion, device, task="binary"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)

            if isinstance(outputs, tuple):
                outputs = outputs[0]

            loss = criterion(outputs, batch_y)
            total_loss += loss.item()

            if task == "regression":
                preds = outputs.squeeze(-1)
                all_preds.extend(preds.cpu().numpy())
            else:
                probs = torch.softmax(outputs, dim=1)
                preds = probs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

            all_targets.extend(batch_y.cpu().numpy())

    avg_loss = total_loss / len(loader)
    all_targets = np.array(all_targets)

    metrics = {"loss": avg_loss}

    if task == "regression":
        metrics["mse"] = mean_squared_error(all_targets, all_preds)
        metrics["r2"] = r2_score(all_targets, all_preds)
        metrics["rmse"] = np.sqrt(metrics["mse"])
    else:
        metrics["accuracy"] = accuracy_score(all_targets, all_preds)
        if len(np.unique(all_targets)) == 2:
            try:
                metrics["auc"] = roc_auc_score(all_targets, all_probs)
            except ValueError:
                metrics["auc"] = float("nan")

    return avg_loss, metrics


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch_X, batch_y in loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()

        outputs = model(batch_X)

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        loss = criterion(outputs, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    args = parse_args()
    set_seed(args.seed)

    # Create directories
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load dataset
    print(f"Loading dataset: {args.dataset}")
    dataset_kwargs = {}
    if args.dataset.endswith(".csv"):
        dataset_kwargs = {"target": args.target}
    dataset = get_dataset(args.dataset, **dataset_kwargs)

    print(f"  Task: {dataset.task}")
    print(f"  Samples: train={len(dataset.y_train)}, val={len(dataset.y_val)}, test={len(dataset.y_test)}")
    print(f"  Numerical features: {len(dataset.numeric_cols)}")
    print(f"  Categorical features: {len(dataset.categorical_cols)}")
    print(f"  Classes: {dataset.n_classes}")

    # Preprocessing
    print("Preprocessing...")
    pipeline = Pipeline(numeric_strategy="standard", cat_strategy="label")
    X_train = pipeline.fit_transform(
        dataset.X_train, dataset.numeric_cols, dataset.categorical_cols
    )
    X_val = pipeline.transform(dataset.X_val)
    X_test = pipeline.transform(dataset.X_test)

    # Get cardinalities
    cat_cardinalities = dataset.get_cat_cardinalities()
    input_dim = X_train.shape[1]
    n_num_features = len(dataset.numeric_cols)
    n_cat_features = len(dataset.categorical_cols)

    # Build model
    print(f"Building model: {args.model}")
    model = create_model(
        args, input_dim, dataset.n_classes,
        cat_cardinalities, n_num_features, n_cat_features
    ).to(device)

    # Prepare data loaders
    y_train = torch.tensor(dataset.y_train, dtype=torch.long if dataset.task != "regression" else torch.float)
    y_val = torch.tensor(dataset.y_val, dtype=torch.long if dataset.task != "regression" else torch.float)
    y_test = torch.tensor(dataset.y_test, dtype=torch.long if dataset.task != "regression" else torch.float)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train.values, dtype=torch.float), y_train),
        batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val.values, dtype=torch.float), y_val),
        batch_size=args.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test.values, dtype=torch.float), y_test),
        batch_size=args.batch_size, shuffle=False
    )

    # Loss and optimizer
    if dataset.task == "regression":
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )

    # WandB
    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, config=vars(args))
        wandb.watch(model)

    # Evaluation only
    if args.eval_only:
        if args.checkpoint and os.path.exists(args.checkpoint):
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
            test_loss, test_metrics = evaluate(model, test_loader, criterion, device, dataset.task)
            print(f"\nTest Results:")
            for k, v in test_metrics.items():
                print(f"  {k}: {v:.4f}")
        return

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, dataset.task)

        # LR scheduling
        scheduler.step(val_loss)

        # Logging
        log_str = f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        if "accuracy" in val_metrics:
            log_str += f" | Val Acc: {val_metrics['accuracy']:.4f}"
        if "auc" in val_metrics:
            log_str += f" | Val AUC: {val_metrics['auc']:.4f}"
        if "rmse" in val_metrics:
            log_str += f" | Val RMSE: {val_metrics['rmse']:.4f}"
        print(log_str)

        if args.wandb:
            import wandb
            wandb.log({"train_loss": train_loss, "val_loss": val_loss, **val_metrics})

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            checkpoint_path = os.path.join(
                args.checkpoint_dir,
                f"{args.model}_{args.dataset}_best.pt"
            )
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        else:
            patience_counter += 1

        if patience_counter >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    # Final evaluation on test set
    print(f"\nBest epoch: {best_epoch}")
    checkpoint_path = os.path.join(args.checkpoint_dir, f"{args.model}_{args.dataset}_best.pt")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_metrics = evaluate(model, test_loader, criterion, device, dataset.task)

    print(f"\n=== Test Results ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save results
    results = {
        "model": args.model,
        "dataset": args.dataset,
        "best_epoch": best_epoch,
        "test": test_metrics,
    }
    results_path = os.path.join(args.log_dir, f"{args.model}_{args.dataset}_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    if args.wandb:
        import wandb
        wandb.log({f"test_{k}": v for k, v in test_metrics.items()})
        wandb.finish()

    print("\nDone!")


if __name__ == "__main__":
    main()
