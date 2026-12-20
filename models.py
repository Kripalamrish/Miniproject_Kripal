import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

spike_grad = surrogate.fast_sigmoid(slope=25)
MAX_LEN = 64

class CNNErrorDetector(nn.Module):
    def __init__(self, vocab_size):
        super(CNNErrorDetector, self).__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv1 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.squeeze(-1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

class SNNErrorDetector(nn.Module):
    def __init__(self, vocab_size):
        super(SNNErrorDetector, self).__init__()
        self.num_steps = 25
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.fc1 = nn.Linear(MAX_LEN * 32, 128)
        self.fc2 = nn.Linear(128, 2)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, x):
        x = self.embedding(x)
        x = x.view(x.size(0), -1)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spike_sum = torch.zeros(x.size(0), 2, device=x.device)

        for _ in range(self.num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spike_sum += spk2
        return spike_sum