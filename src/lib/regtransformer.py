import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_heads=4, num_layers=2):
        super().__init__()
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, dim_feedforward=hidden_dim
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.projector = nn.Linear(input_dim, 64) 

    def forward(self, x):
        x = self.transformer(x.unsqueeze(1))  # Add sequence dimension
        x = self.projector(x.squeeze(1))  # Project output to smaller dim
        return x


class TransformerCellClassifier(nn.Module):
    def __init__(self, base_encoder, num_classes=1):
        super().__init__()
        self.encoder = base_encoder
        self.fc = nn.Linear(64, num_classes) 

    def forward(self, x):
        x = self.encoder(x)
        return torch.sigmoid(self.fc(x))

class RegTransformer:
    def __init__(self, input_size, hidden_dim=64, num_heads=2, num_layers=1, device='cpu'):
        self.device = device
        self.encoder = TransformerEncoder(input_size, hidden_dim, num_heads, num_layers).to(device)
        self.model = TransformerCellClassifier(self.encoder).to(device)
        
    def pretrain(self, X, y, num_epochs=10, learning_rate=1e-3, batch_size=32):
        """Pretrain encoder with contrastive learning"""
        # Create augmented data for contrastive learning
        X_cpu = X.cpu()  # Move tensors to CPU for preprocessing
        noise = torch.randn_like(X_cpu) * 0.01
        X_aug = X_cpu + noise
        
        dataset = torch.utils.data.TensorDataset(X_cpu, X_aug)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.Adam(self.encoder.parameters(), lr=learning_rate)
        contrastive_loss = nn.CosineSimilarity(dim=1)
        
        self.encoder.train()
        for epoch in range(num_epochs):
            for x, x_aug in train_loader:
                x, x_aug = x.to(self.device), x_aug.to(self.device)  # Move to GPU only for processing
                optimizer.zero_grad()
                emb_x = self.encoder(x)
                emb_x_aug = self.encoder(x_aug)
                # Maximize similarity between original and augmented samples
                loss = 1 - contrastive_loss(emb_x, emb_x_aug).mean()
                loss.backward()
                optimizer.step()
                torch.cuda.empty_cache()  # Free up GPU memory
    
    def fine_tune(self, X, y, num_epochs=10, learning_rate=1e-3, batch_size=32):
        """Fine-tune the classifier for regenerative cell identification"""
        X_cpu, y_cpu = X.cpu(), y.cpu()  # Move to CPU for dataset creation
        dataset = torch.utils.data.TensorDataset(X_cpu, y_cpu)
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.BCELoss()
        
        self.model.train()
        for epoch in range(num_epochs):
            for x, labels in train_loader:
                x, labels = x.to(self.device), labels.to(self.device)  # Move to GPU for processing
                optimizer.zero_grad()
                outputs = self.model(x)
                loss = criterion(outputs, labels.unsqueeze(1))
                loss.backward()
                optimizer.step()
                torch.cuda.empty_cache()  # Free up GPU memory