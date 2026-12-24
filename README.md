# Project Summary

## Title
Real-Time Code Syntax Error Detection Using Spiking Neural Networks (SNNs):
Empirical Benchmark Analysis of Energy, Latency, and Memory Footprint on Edge CPUs

## Core Idea
Standard deep learning models like 1D CNNs rely on continuous floating-point matrix operations
that consume higher active RAM on regular CPUs. This project evaluates a neuromorphic
alternative—a Leaky Integrate-and-Fire (LIF) Spiking Neural Network (SNNErrorDetector via
snntorch) that communicates using sparse binary spikes (0 or 1)—against a lightweight 1D CNN
(CNNErrorDetector) on the exact same character-tokenized dataset (1,000 snippets, MAX_LEN = 64)
on non-specialized edge CPUs.

## Use Cases
- Severely RAM-Constrained Edge Devices: Static syntax checking on microcontrollers and
  low-memory hardware (e.g., ESP32 or Raspberry Pi Pico-class nodes) where dynamic RAM
  budgets are strictly bounded.
- Zero-False-Alarm Alerting: Scenarios where flagging a valid line of code as an error is
  unacceptable, leveraging the SNN's 100% precision.
- Offline & Privacy-Sensitive Environments: Air-gapped local code screening where source
  code cannot leave the machine.
- Fast Desktop Batch Scanning: Using the 1D CNN pipeline for low-latency, high-recall syntax
  validation across larger code blocks on standard CPU machines.

## Observed Outputs
- Classification Metrics:
  - 1D CNN: 92.00% accuracy, 88.89% precision, 96.00% recall, 0.9231 F1-score.
  - LIF SNN: 54.50% accuracy, 100.00% precision (zero false alarms), 9.00% recall,
    0.1651 F1-score (under the 5-epoch budget).
- Execution Latency:
  - 1D CNN: 2.02–2.09 s training time | 26.36–43.34 ms inference latency.
  - LIF SNN: 27.48–29.62 s training time | 526.61–822.67 ms inference latency
    (due to CPU loop overhead of emulating T = 25 discrete time steps in software).
- Memory & Disk Footprint:
  - 1D CNN: 0.0320 MB disk size | 65.25–70.77 MB dynamic RAM delta (RSS).
  - LIF SNN: 1.0113 MB disk size | 6.08–6.80 MB dynamic RAM delta (RSS)
    (~10.8x reduction in active RAM).
