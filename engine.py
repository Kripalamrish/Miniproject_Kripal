import torch
import time
import os
import psutil
import numpy as np

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)

def get_model_size_mb(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / (1024 ** 2)

def train_model(model, loader, optimizer, criterion, device, epochs=50):
    model.train()
    history = []
    start_time = time.time()

    for epoch in range(epochs):
        correct = 0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == yb).sum().item()
            total += yb.size(0)

        accuracy = correct / total
        history.append(accuracy)
        print(f"Epoch {epoch+1}/{epochs} Accuracy: {accuracy:.4f}")

    training_time = time.time() - start_time
    return history, training_time

def evaluate_model(model, loader, device):
    model.eval()
    predictions = []
    actual_labels = []
    start_time = time.time()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            outputs = model(xb)
            pred = outputs.argmax(dim=1)
            predictions.extend(pred.cpu().numpy())
            actual_labels.extend(yb.numpy())

    inference_time = time.time() - start_time
    return np.array(predictions), np.array(actual_labels), inference_time