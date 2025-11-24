"""
Neural network models for heart sound classification - RNN ONLY
"""
import torch.nn as nn
import torch.nn.functional as F


class RNN(nn.Module):
    """Simple RNN for heart sound classification"""

    def __init__(self, num_classes=2, input_size=128, hidden_size=128,
                 num_layers=2, dropout_rate=0.5, bidirectional=True):
        super(RNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # RNN layers
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional,
            nonlinearity='tanh'
        )

        # Fully connected layers
        fc_input_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc1 = nn.Linear(fc_input_size, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (batch, channels, freq, time) for spectrograms
        # or (batch, channels, time) for 1D sequences

        # Reshape for RNN: need (batch, time, features)
        if len(x.shape) == 4:  # (batch, channel, freq, time)
            batch_size, channels, freq, time = x.size()
            x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
            x = x.contiguous().view(batch_size, time, channels * freq)
        elif len(x.shape) == 3:  # (batch, channels, time)
            batch_size, channels, time = x.size()
            x = x.permute(0, 2, 1)  # (batch, time, channels)

        # RNN forward pass
        # rnn_out shape: (batch, time, hidden_size * num_directions)
        rnn_out, h_n = self.rnn(x)

        # Use last time step output
        x = rnn_out[:, -1, :]  # (batch, hidden_size * num_directions)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def get_model(model_name='rnn', num_classes=2, input_size=128):
    """Factory function to get model by name - RNN ONLY"""
    if model_name.lower() != 'rnn':
        print(f"Warning: Only RNN model is available. Requested '{model_name}' but returning RNN.")

    return RNN(num_classes=num_classes, input_size=input_size)
