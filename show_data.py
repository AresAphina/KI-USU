"""
Module for generating the final evaluation dashboard.
Loads the trained model, evaluates it on the test dataset,
and visualizes the results using matplotlib and seaborn.
"""
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

from model import SteamHitPredictor
from data import get_dataloaders

def generate_dashboard():
    """
    Executes the evaluation pipeline and generates 3 visual windows:
    1. Confusion Matrix (Heatmap)
    2. ROC Curve
    3. Top-20 Games Bar Chart
    """
    print("="*50)
    print(" RUNNING FINAL STEAM MODEL ANALYSIS")
    print("="*50)
    
    # Device configuration and data loading
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1] Preparing data and loading model on {device}...")
    _, test_loader, input_size = get_dataloaders('dataset/steam.csv', batch_size=64)

    # Initialize the model and load the best weights saved by Early Stopping
    model = SteamHitPredictor(input_features=input_size).to(device)
    model.load_state_dict(torch.load("steam_hit_model_best.pth", weights_only=True))
    model.eval() # Strictly set to evaluation mode

    print("[2] Running test set through the model...")
    all_probs = []
    all_preds = []
    all_targets = []

    with torch.no_grad(): # Disable gradients to save memory during inference
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            
            # Extract probabilities and convert to binary predictions (threshold 0.5)
            probs = outputs.cpu().numpy()
            preds = (outputs >= 0.5).float().cpu().numpy()
            targets = batch_y.cpu().numpy()
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets)

    # --- CONSOLE OUTPUT ---
    print("\n[3] Text Classification Report:")
    print("-" * 50)
    print(classification_report(all_targets, all_preds, target_names=["Flop (0)", "Hit (1)"]))
    print("-" * 50)

    print("[4] Generating visual windows (Confusion Matrix, ROC Curve, Top-20)...")
    
    # We create three independent figures so they don't overlap
    
    # ==========================================
    # WINDOW 1: CONFUSION MATRIX
    # ==========================================
    fig1 = plt.figure(figsize=(7, 5))
    cm = confusion_matrix(all_targets, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["Predicted Flop", "Predicted Hit"],
                yticklabels=["Actual Flop", "Actual Hit"])
    plt.title('Confusion Matrix')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')

    # ==========================================
    # WINDOW 2: ROC CURVE
    # ==========================================
    fig2 = plt.figure(figsize=(7, 5))
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Random guess baseline
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # ==========================================
    # WINDOW 3: TOP-20 GAMES
    # ==========================================
    df = pd.read_csv('dataset/steam.csv')
    df['total_reviews'] = df['positive_ratings'] + df['negative_ratings']
    
    # Filter out games with fewer than 10k reviews
    popular = df[df['total_reviews'] > 10000].copy()
    popular['rating_ratio'] = popular['positive_ratings'] / popular['total_reviews']
    top_20 = popular.sort_values(by=['rating_ratio', 'total_reviews'], ascending=[False, False]).head(20)
    
    fig3 = plt.figure(figsize=(10, 8))
    # Build a horizontal bar chart
    sns.barplot(x=top_20['rating_ratio'] * 100, y=top_20['name'], hue=top_20['name'], palette="viridis", legend=False)
    plt.title('Top-20 Highest Rated Steam Games (>10k reviews)')
    plt.xlabel('Positive Reviews Percentage (%)')
    plt.ylabel('Game Title')
    plt.xlim(95, 100) # Crop the X-axis for better visual differentiation (hits are 97%+)
    plt.tight_layout() # Prevent long titles from being cut off
    
    # Display all generated figures simultaneously
    plt.show()

if __name__ == "__main__":
    generate_dashboard()