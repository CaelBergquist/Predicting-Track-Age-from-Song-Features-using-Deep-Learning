import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.utils import resample
import matplotlib.pyplot as plt

num_features = 14

def parse_year(date_str):
    date_str = str(date_str).strip()
    if date_str.isdigit():
        return int(date_str)
    try:
        dt = datetime.strptime(date_str, "%m/%d/%Y")
        return dt.year
    except:
        pass
    try:
        return datetime.fromisoformat(date_str).year
    except:
        pass
    return np.nan

def normalize_features(X):
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-8
    return (X - mean) / std, mean, std

def balance_dataset_by_decade(df, min_songs_per_decade=100):
    """Balance dataset so each decade has equal representation"""
    decades = (df['Year'] // 10) * 10
    decade_counts = decades.value_counts()
    
    print(f"\nOriginal dataset distribution:")
    for decade in sorted(decade_counts.index):
        print(f"  {int(decade)}s: {decade_counts[decade]} songs")
    
    # Remove decades with very few songs (< 50)
    valid_decades = decade_counts[decade_counts >= 50].index
    df = df[decades.isin(valid_decades)]
    decades = (df['Year'] // 10) * 10
    decade_counts = decades.value_counts()
    
    # Use a reasonable target (median or specified minimum)
    target_count = max(min_songs_per_decade, int(decade_counts.median()))
    print(f"\nBalancing to {target_count} songs per decade...")
    
    balanced_dfs = []
    for decade in sorted(decade_counts.index):
        decade_df = df[decades == decade]
        if len(decade_df) >= target_count:
            # Undersample: randomly select target_count songs
            balanced_df = resample(decade_df, n_samples=target_count, 
                                   random_state=42, replace=False)
        else:
            # Oversample: duplicate songs to reach target_count
            balanced_df = resample(decade_df, n_samples=target_count, 
                                   random_state=42, replace=True)
        balanced_dfs.append(balanced_df)
    
    df_balanced = pd.concat(balanced_dfs, ignore_index=True)
    
    print(f"\nBalanced dataset: {len(df_balanced)} total songs")
    balanced_decades = (df_balanced['Year'] // 10) * 10
    for decade in sorted(balanced_decades.unique()):
        count = (balanced_decades == decade).sum()
        print(f"  {int(decade)}s: {count} songs")
    
    return df_balanced

def load_song_data(csv_path, balance=True):
    df = pd.read_csv(csv_path)
    df["Year"] = df["Album Release Date"].apply(parse_year)
    df = df.dropna(subset=["Year"])
    df["Explicit"] = df["Explicit"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0})
    
    # Balance dataset by decade
    if balance:
        df = balance_dataset_by_decade(df)
    
    feature_cols = [
        "Track Duration (ms)", "Explicit", "Popularity", "Danceability",
        "Energy", "Key", "Loudness", "Speechiness", "Acousticness",
        "Instrumentalness", "Liveness", "Valence", "Tempo", "Time Signature"
    ]
    
    X = df[feature_cols].astype(np.float32).to_numpy()
    y = df["Year"].astype(np.float32).to_numpy()
    
    # Store year statistics for denormalization later
    year_mean = y.mean()
    year_std = y.std()
    
    return X, y, feature_cols, year_mean, year_std

class ImprovedYearPredictor(nn.Module):
    """Larger network with batch normalization for better training"""
    def __init__(self, input_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

class SongDataset(Dataset):
    def __init__(self, X, y, normalize_y=False, y_mean=None, y_std=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        
        # Normalize target years 
        if normalize_y and y_mean is not None and y_std is not None:
            self.y = (self.y - y_mean) / y_std
            self.y_mean = y_mean
            self.y_std = y_std
            self.normalized = True
        else:
            self.normalized = False

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def evaluate_model(model, data_loader, criterion, y_mean=None, y_std=None, denormalize=False):
    model.eval()
    all_preds = []
    all_actual = []
    total_loss = 0
    
    with torch.no_grad():
        for Xb, yb in data_loader:
            pred = model(Xb)
            loss = criterion(pred, yb)
            total_loss += loss.item() * len(Xb)
            all_preds.append(pred.squeeze().numpy())
            all_actual.append(yb.squeeze().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_actual = np.concatenate(all_actual)
    
    # Denormalize predictions and actuals back to year scale
    if denormalize and y_mean is not None and y_std is not None:
        all_preds = all_preds * y_std + y_mean
        all_actual = all_actual * y_std + y_mean
    
    mse = np.mean((all_preds - all_actual) ** 2)
    mae = mean_absolute_error(all_actual, all_preds)
    r2 = r2_score(all_actual, all_preds)
    errors = all_preds - all_actual
    
    metrics = {
        'mse': mse,
        'rmse': np.sqrt(mse),
        'mae': mae,
        'r2': r2,
        'median_error': np.median(np.abs(errors)),
        'predictions': all_preds,
        'actual': all_actual,
        'errors': errors
    }
    
    return metrics

def plot_comprehensive_results(train_losses, val_losses, test_metrics, baseline_mae):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Training curves
    axes[0, 0].plot(train_losses, label="Train Loss", linewidth=2)
    axes[0, 0].plot(val_losses, label="Val Loss", linewidth=2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("MSE Loss")
    axes[0, 0].set_title("Training & Validation Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Predicted vs Actual
    axes[0, 1].scatter(test_metrics['actual'], test_metrics['predictions'], 
                       alpha=0.5, s=30)
    min_year = min(test_metrics['actual'].min(), test_metrics['predictions'].min())
    max_year = max(test_metrics['actual'].max(), test_metrics['predictions'].max())
    axes[0, 1].plot([min_year, max_year], [min_year, max_year], 
                    'r--', linewidth=2, label='Perfect prediction')
    axes[0, 1].set_xlabel("Actual Year")
    axes[0, 1].set_ylabel("Predicted Year")
    title_color = 'green' if test_metrics['r2'] > 0 else 'red'
    axes[0, 1].set_title(f"Predicted vs Actual (R² = {test_metrics['r2']:.3f})", 
                         color=title_color, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Error distribution
    axes[1, 0].hist(test_metrics['errors'], bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].axvline(0, color='r', linestyle='--', linewidth=2, label='Zero error')
    axes[1, 0].set_xlabel("Prediction Error (years)")
    axes[1, 0].set_ylabel("Count")
    
    # Compare to baseline
    mae_color = 'green' if test_metrics['mae'] < baseline_mae else 'red'
    improvement = ((baseline_mae - test_metrics['mae']) / baseline_mae) * 100
    axes[1, 0].set_title(
        f"Error Distribution\nMAE = {test_metrics['mae']:.2f} years "
        f"({improvement:+.1f}% vs baseline {baseline_mae:.1f})",
        color=mae_color, fontweight='bold'
    )
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Error by decade
    decades = (test_metrics['actual'] // 10) * 10
    unique_decades = sorted(np.unique(decades))
    decade_errors = [np.abs(test_metrics['errors'][decades == d]) 
                     for d in unique_decades]
    
    axes[1, 1].boxplot(decade_errors, labels=[f"{int(d)}s" for d in unique_decades])
    axes[1, 1].set_xlabel("Decade")
    axes[1, 1].set_ylabel("Absolute Error (years)")
    axes[1, 1].set_title("Prediction Error by Decade")
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()

# MAIN TRAINING SCRIPT

print("="*60)
print("SONG YEAR PREDICTION - VERSION 2.2")
print("="*60)

# Load and balance data
X, y, cols, year_mean, year_std = load_song_data("songs.csv", balance=True)
X, mean, std = normalize_features(X)

print(f"\nYear statistics: mean={year_mean:.1f}, std={year_std:.1f}")

# Calculate baseline for comparison
baseline_mae = np.mean(np.abs(y - y.mean()))
print(f"\n🎯 Baseline MAE (always predict mean): {baseline_mae:.2f} years")
print(f"   Target MAE: {baseline_mae * 0.7:.2f}-{baseline_mae * 0.85:.2f} years (15-30% improvement)")

# Split: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

print(f"\nDataset sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# Create dataloaders WITH normalized targets
train_ds = SongDataset(X_train, y_train, normalize_y=True, y_mean=year_mean, y_std=year_std)
val_ds = SongDataset(X_val, y_val, normalize_y=True, y_mean=year_mean, y_std=year_std)
test_ds = SongDataset(X_test, y_test, normalize_y=True, y_mean=year_mean, y_std=year_std)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)

# Initialize model with larger capacity
model = ImprovedYearPredictor(input_dim=num_features, dropout=0.1)
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                   factor=0.5, patience=5)

# Training loop
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience = 15
patience_counter = 0

num_epochs = 100

print("\n" + "="*60)
print("TRAINING")
print("="*60)

for epoch in range(num_epochs):
    # Training
    model.train()
    batch_losses = []
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    
    train_loss = sum(batch_losses) / len(batch_losses)
    train_losses.append(train_loss)
    
    # Validation
    model.eval()
    val_batch_losses = []
    with torch.no_grad():
        for Xb, yb in val_loader:
            pred = model(Xb)
            loss = criterion(pred, yb)
            val_batch_losses.append(loss.item())
    
    val_loss = sum(val_batch_losses) / len(val_batch_losses)
    val_losses.append(val_loss)
    
    # Learning rate scheduling
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    
    # Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{num_epochs}  Train: {train_loss:.4f}  Val: {val_loss:.4f}  LR: {current_lr:.6f}")
    
    if patience_counter >= patience:
        print(f"\nEarly stopping at epoch {epoch+1}")
        break

# Load best model for testing
model.load_state_dict(torch.load('best_model.pth'))

# Evaluate on test set
print("\n" + "="*60)
print("TEST SET EVALUATION")
print("="*60)

test_metrics = evaluate_model(model, test_loader, criterion, 
                               y_mean=year_mean, y_std=year_std, denormalize=True)

print(f"\nTest Set Results:")
print(f"  RMSE:         {test_metrics['rmse']:.2f} years")
print(f"  MAE:          {test_metrics['mae']:.2f} years")
print(f"  Median Error: {test_metrics['median_error']:.2f} years")
print(f"  R² Score:     {test_metrics['r2']:.4f}")

# Compare to baseline
improvement = ((baseline_mae - test_metrics['mae']) / baseline_mae) * 100
print(f"\n Comparison to Baseline:")
print(f"  Baseline MAE:    {baseline_mae:.2f} years")
print(f"  Model MAE:       {test_metrics['mae']:.2f} years")
if test_metrics['mae'] < baseline_mae:
    print(f"   Improvement:   {improvement:.1f}% better!")
else:
    print(f"   Performance:   {abs(improvement):.1f}% worse")

# Error percentiles
errors_abs = np.abs(test_metrics['errors'])
print(f"\nError Percentiles:")
print(f"  25th: {np.percentile(errors_abs, 25):.2f} years")
print(f"  50th: {np.percentile(errors_abs, 50):.2f} years")
print(f"  75th: {np.percentile(errors_abs, 75):.2f} years")
print(f"  95th: {np.percentile(errors_abs, 95):.2f} years")

# Visualize results
plot_comprehensive_results(train_losses, val_losses, test_metrics, baseline_mae)

print("\n✓ Model saved as 'best_model.pth'")

# Final verdict
print("\n" + "="*60)
print("FINAL VERDICT")
print("="*60)
if test_metrics['r2'] > 0.2 and test_metrics['mae'] < baseline_mae * 0.85:
    print("  SUCCESS: Model learned useful patterns!")
    print("  The model beats the baseline significantly.")
elif test_metrics['r2'] > 0 and test_metrics['mae'] < baseline_mae:
    print("  MODERATE SUCCESS: Model shows some learning.")
    print("  There's room for improvement, but it's beating baseline.")
else:
    print("  LIMITED SUCCESS: Model struggles with this task.")
    print("  This confirms that audio features weakly predict year.")
    print("  Consider: decade classification or ensemble methods.")