import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from dataset import get_dataloaders
from models import CNNErrorDetector, SNNErrorDetector
from engine import train_model, evaluate_model, get_model_size_mb, get_memory_mb

def add_bar_labels(ax, rects):
    """Annotates numeric values on top of bars"""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Allocated Execution Device: {DEVICE}")

    # 1. Load Dataset Pipeline
    print("📦 Loading and tokenizing code samples...")
    train_loader, test_loader, vocab_size = get_dataloaders(batch_size=4)

    # 2. Build Models
    cnn_model = CNNErrorDetector(vocab_size).to(DEVICE)
    snn_model = SNNErrorDetector(vocab_size).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # 3. Train CNN & Track Hardware Usage
    print("\n🎬 Training CNN Architecture...")
    cnn_mem_before = get_memory_mb()
    cnn_optimizer = optim.AdamW(cnn_model.parameters(), lr=0.001)
    _, cnn_train_time = train_model(cnn_model, train_loader, cnn_optimizer, criterion, DEVICE, epochs=5)
    cnn_mem_after = get_memory_mb()
    cnn_ram_used = max(0.001, cnn_mem_after - cnn_mem_before)
    cnn_model_size = get_model_size_mb(cnn_model)

    # 4. Train SNN & Track Hardware Usage
    print("\n🎬 Training SNN Architecture...")
    snn_mem_before = get_memory_mb()
    snn_optimizer = optim.AdamW(snn_model.parameters(), lr=0.001)
    _, snn_train_time = train_model(snn_model, train_loader, snn_optimizer, criterion, DEVICE, epochs=5)
    snn_mem_after = get_memory_mb()
    snn_ram_used = max(0.001, snn_mem_after - snn_mem_before)
    snn_model_size = get_model_size_mb(snn_model)

    # 5. Evaluate Performance Metrics
    print("\n📊 Computing Performance Benchmarks...")
    cnn_preds, cnn_true, cnn_infer = evaluate_model(cnn_model, test_loader, DEVICE)
    snn_preds, snn_true, snn_infer = evaluate_model(snn_model, test_loader, DEVICE)

    cnn_acc = accuracy_score(cnn_true, cnn_preds)
    cnn_prec = precision_score(cnn_true, cnn_preds, zero_division=0)
    cnn_rec = recall_score(cnn_true, cnn_preds, zero_division=0)
    cnn_f1 = f1_score(cnn_true, cnn_preds, zero_division=0)

    snn_acc = accuracy_score(snn_true, snn_preds)
    snn_prec = precision_score(snn_true, snn_preds, zero_division=0)
    snn_rec = recall_score(snn_true, snn_preds, zero_division=0)
    snn_f1 = f1_score(snn_true, snn_preds, zero_division=0)

    width = 0.35

    # -------------------------------------------------------------
    # GRAPH 1: Classification Quality Metrics
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics_list = ["Accuracy", "Precision", "Recall", "F1 Score"]
    x1 = np.arange(len(metrics_list))
    r1 = ax.bar(x1 - width/2, [cnn_acc, cnn_prec, cnn_rec, cnn_f1], width, label='CNN', color='#1d4ed8')
    r2 = ax.bar(x1 + width/2, [snn_acc, snn_prec, snn_rec, snn_f1], width, label='SNN', color='#b91c1c')
    
    ax.set_title('Classification Performance Comparison (0.0 - 1.0)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x1)
    ax.set_xticklabels(metrics_list, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    add_bar_labels(ax, r1); add_bar_labels(ax, r2)
    plt.tight_layout()
    plt.savefig('chart_1_metrics.png', dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # GRAPH 2: Execution Time & Latency
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    time_list = ["Train Time (sec)", "Inference Latency (ms)"]
    x2 = np.arange(len(time_list))
    r3 = ax.bar(x2 - width/2, [cnn_train_time, cnn_infer * 1000], width, label='CNN', color='#1d4ed8')
    r4 = ax.bar(x2 + width/2, [snn_train_time, snn_infer * 1000], width, label='SNN', color='#b91c1c')
    
    ax.set_title('Execution Time Benchmarks (Lower is Better)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x2)
    ax.set_xticklabels(time_list, fontsize=10)
    ax.legend(frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    add_bar_labels(ax, r3); add_bar_labels(ax, r4)
    plt.tight_layout()
    plt.savefig('chart_2_latencies.png', dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # GRAPH 3: Hardware Memory & Size Footprint
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    hw_list = ["Model Disk Size (MB)", "RAM Usage Delta (MB)"]
    x3 = np.arange(len(hw_list))
    r5 = ax.bar(x3 - width/2, [cnn_model_size, cnn_ram_used], width, label='CNN', color='#1d4ed8')
    r6 = ax.bar(x3 + width/2, [snn_model_size, snn_ram_used], width, label='SNN', color='#b91c1c')
    
    ax.set_title('Hardware Resource Consumption (Lower is Better)', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks(x3)
    ax.set_xticklabels(hw_list, fontsize=10)
    ax.legend(frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    add_bar_labels(ax, r5); add_bar_labels(ax, r6)
    plt.tight_layout()
    plt.savefig('chart_3_hardware.png', dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # PRINT 3 SEPARATE MODULAR TABLES TO CONSOLE
    # -------------------------------------------------------------
    print("\n" + "="*70)
    print("TABLE 1: CLASSIFICATION PERFORMANCE METRICS")
    print("="*70)
    df_metrics = pd.DataFrame({
        'Model': ['CNN', 'SNN'],
        'Accuracy': [f"{cnn_acc:.4f}", f"{snn_acc:.4f}"],
        'Precision': [f"{cnn_prec:.4f}", f"{snn_prec:.4f}"],
        'Recall': [f"{cnn_rec:.4f}", f"{snn_rec:.4f}"],
        'F1 Score': [f"{cnn_f1:.4f}", f"{snn_f1:.4f}"]
    })
    print(df_metrics.to_string(index=False))

    print("\n" + "="*70)
    print("TABLE 2: TEMPORAL EXECUTION & LATENCY BENCHMARKS")
    print("="*70)
    df_latency = pd.DataFrame({
        'Model': ['CNN', 'SNN'],
        'Train Time (sec)': [f"{cnn_train_time:.4f} s", f"{snn_train_time:.4f} s"],
        'Inference Latency (ms)': [f"{cnn_infer * 1000:.4f} ms", f"{snn_infer * 1000:.4f} ms"]
    })
    print(df_latency.to_string(index=False))

    print("\n" + "="*70)
    print("TABLE 3: HARDWARE RESOURCE & MEMORY FOOTPRINT")
    print("="*70)
    df_hardware = pd.DataFrame({
        'Model': ['CNN', 'SNN'],
        'Disk Model Size (MB)': [f"{cnn_model_size:.4f} MB", f"{snn_model_size:.4f} MB"],
        'RAM Usage Delta (MB)': [f"{cnn_ram_used:.4f} MB", f"{snn_ram_used:.4f} MB"]
    })
    print(df_hardware.to_string(index=False))
    print("="*70)

    print("\n✅ Execution Finished! 3 High-Res Charts Saved to Project Folder:")
    print("   ├── chart_1_metrics.png")
    print("   ├── chart_2_latencies.png")
    print("   └── chart_3_hardware.png")

if __name__ == "__main__":
    main()