#!/usr/bin/env python3
"""
Simple script to test latent space quality for an existing VAE model.

Usage:
    python test_latent_quality.py --model_path exp/vae/best_model.pth --data_path data/AllSZ_processed.csv
"""

import argparse
import numpy as np
import pandas as pd
import torch
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from scripts.vae.latent_space_analysis import analyze_latent_space
from scripts.vae.vae_tabular import TabVAE
from scripts.data_utils import TabularDataset


def load_model_and_data(model_path: str, data_path: str, device: str):
    """Load trained VAE model and test data."""
    
    # Load model configuration
    config_path = model_path.replace('.pth', '_config.json')
    if os.path.exists(config_path):
        import json
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"Loaded config from {config_path}")
    else:
        # Default configuration
        config = {
            "z_dim": 64,
            "emb_dim": 4,
            "hidden_dim": 128,
            "nhead": 8,
            "batch_size": 128
        }
        print(f"Using default config (config file not found at {config_path})")
    
    # Load data to get dimensions
    print(f"Loading data from {data_path}")
    data = pd.read_csv(data_path)
    
    # Identify column types (simplified - adapt based on your actual data format)
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = []  # Add your categorical column identification logic
    ordinal_cols = []      # Add your ordinal column identification logic
    
    # Remove target columns if present
    target_cols = ['target', 'label', 'y']  # Add your target column names
    numeric_cols = [col for col in numeric_cols if col not in target_cols]
    
    print(f"Found {len(numeric_cols)} numeric columns")
    print(f"Found {len(categorical_cols)} categorical columns")
    print(f"Found {len(ordinal_cols)} ordinal columns")
    
    # Prepare data
    X_num = data[numeric_cols].values if numeric_cols else None
    X_cat = data[categorical_cols].values.astype(int) if categorical_cols else None
    X_ord = data[ordinal_cols].values.astype(int) if ordinal_cols else None
    
    # Get cardinalities
    cat_cardinalities = [len(data[col].unique()) for col in categorical_cols] if categorical_cols else []
    ord_cardinalities = [len(data[col].unique()) for col in ordinal_cols] if ordinal_cols else []
    
    # Create model
    model = TabVAE(
        n_num=X_num.shape[1] if X_num is not None else 0,
        cat_cardinalities=cat_cardinalities,
        ord_cardinalities=ord_cardinalities,
        emb_dim=config.get("emb_dim", 4),
        hidden_dim=config.get("hidden_dim", 128),
        z_dim=config.get("z_dim", 64),
        nhead=config.get("nhead", 8)
    )
    
    # Load model weights
    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # Create dataset and dataloader
    dataset = TabularDataset(X_num, X_cat, X_ord)
    from torch.utils.data import DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=config.get("batch_size", 128), 
        shuffle=False
    )
    
    return model, dataloader, config


def main():
    parser = argparse.ArgumentParser(description='Test VAE latent space quality')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to trained VAE model (.pth file)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to test data CSV file')
    parser.add_argument('--output_dir', type=str, default='latent_quality_test',
                        help='Output directory for results and plots')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cpu/cuda/auto)')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for processing')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Load model and data
    try:
        model, dataloader, config = load_model_and_data(args.model_path, args.data_path, device)
        print("Model and data loaded successfully!")
    except Exception as e:
        print(f"Error loading model or data: {e}")
        print("Please check your model path and data format.")
        return
    
    # Run latent space analysis
    print("\n" + "="*60)
    print("RUNNING LATENT SPACE QUALITY ANALYSIS")
    print("="*60)
    
    try:
        metrics = analyze_latent_space(model, dataloader, device, args.output_dir)
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)
        
        # Print key metrics summary
        print(f"\n📊 KEY METRICS SUMMARY:")
        print(f"   • Latent dimensions: {config.get('z_dim', 'unknown')}")
        print(f"   • Active dimensions: {metrics.get('dead_active_dims', 'unknown')}")
        print(f"   • Dead dimension ratio: {metrics.get('dead_total_dead_ratio', 0):.3f}")
        print(f"   • Information capacity: {metrics.get('information_capacity', 0):.3f}")
        print(f"   • Normality (KS p-value): {metrics.get('normality_ks_p_value', 0):.6f}")
        print(f"   • MMD to normal: {metrics.get('mmd_mmd_mean', 0):.4f}")
        print(f"   • Mean Wasserstein: {metrics.get('wasserstein_mean_wasserstein', 0):.4f}")
        print(f"   • Hole candidate ratio: {metrics.get('hole_hole_candidate_ratio', 0):.3f}")
        print(f"   • Neighborhood preservation: {metrics.get('neighborhood_neighborhood_preservation', 0):.3f}")
        print(f"   • Latent stability: {metrics.get('neighborhood_latent_stability', 0):.4f}")
        
        # Quality assessment
        print(f"\n🎯 QUALITY ASSESSMENT:")
        
        # Normality assessment
        ks_p = metrics.get('normality_ks_p_value', 0)
        if ks_p > 0.05:
            print("   ✅ Latent space appears normally distributed (KS test)")
        else:
            print("   ❌ Latent space deviates from normal distribution")
        
        # Dead dimensions assessment
        dead_ratio = metrics.get('dead_total_dead_ratio', 0)
        if dead_ratio < 0.1:
            print("   ✅ Few dead dimensions detected")
        elif dead_ratio < 0.3:
            print("   ⚠️  Moderate number of dead dimensions")
        else:
            print("   ❌ Many dead dimensions - consider reducing latent size")
        
        # Information capacity
        info_cap = metrics.get('information_capacity', 0)
        if info_cap > config.get('z_dim', 64) * 0.5:
            print("   ✅ Good information capacity")
        else:
            print("   ⚠️  Low information capacity")
        
        # Neighborhood preservation
        neigh_pres = metrics.get('neighborhood_neighborhood_preservation', 0)
        if neigh_pres > 0.5:
            print("   ✅ Good neighborhood preservation")
        else:
            print("   ⚠️  Poor neighborhood preservation")
        
        # Hole detection
        hole_ratio = metrics.get('hole_hole_candidate_ratio', 0)
        if hole_ratio < 0.1:
            print("   ✅ Few holes detected in latent space")
        else:
            print("   ⚠️  Potential holes in latent space")
        
        print(f"\n📁 Results saved to: {args.output_dir}/")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
