import torch
import torch.nn as nn


# Extraction des caractéristiques URL
class URLCNN(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 32, padding_idx=0
        )

        self.conv = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=5,
            padding=2
        )

        self.relu = nn.ReLU()

    def forward(self, x):

        mask = x.ne(0)

        x = self.embedding(x)
        x = x.transpose(1, 2)
        x = self.relu(self.conv(x))

        # Ignorer le padding dans le Max Pooling
        x = x.masked_fill(
            ~mask.unsqueeze(1), 0
        )

        return x.max(dim=2).values


# Extraction des caractéristiques textuelles
class TextLSTM(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 64, padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True
        )

    def forward(self, x, lengths):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        # Dernier token valide, sans padding
        indices = lengths - 1

        return output[
            torch.arange(x.size(0), device=x.device),
            indices
        ]


# Modèle de classification
class PhishingModel(nn.Module):

    def __init__(
        self,
        url_vocab_size,
        text_vocab_size,
        mode="fusion"
    ):
        super().__init__()

        self.mode = mode

        if mode in ["url", "fusion"]:
            self.url_model = URLCNN(url_vocab_size)

        if mode in ["text", "fusion"]:
            self.text_model = TextLSTM(text_vocab_size)

        input_size = 128 if mode == "fusion" else 64

        self.classifier = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, urls, texts, lengths):

        if self.mode == "url":

            features = self.url_model(urls)

        elif self.mode == "text":

            features = self.text_model(texts, lengths)

        else:

            url_features = self.url_model(urls)

            text_features = self.text_model(
                texts, lengths
            )

            # Fusion multimodale
            features = torch.cat(
                [url_features, text_features],
                dim=1
            )

        return self.classifier(features).squeeze(1)