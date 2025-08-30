import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from utils.road_encoder import RoadEncoder
from scipy.interpolate import interp1d
import os

from utils.utils import resample_trajectory

# CNN Pretraining Hyperparameters
cnn_config = {
    'data': {
        'road_path': 'dataset/lhy/road.npy',
        'channels': 2,  # Updated to 2 channels
        'road_length': 199,
        'target_length': 200,
        'num_workers': True,
    },
    'model': {
        'image_size': 200,
        'output_seq_len': 40,
        'emb_dim': 128,
        'conv_channels': [32, 64, 128, 128],
        'kernel_size': 5,
        'stride': 2,
        'decoder_channels': [128, 64, 2],  # Updated to 2 channels
    },
    'training': {
        'batch_size': 512,
        'n_epochs': 500,
        'learning_rate': 1e-4,
        'optimizer': 'Adam',
        'loss': 'MSE',
        'snapshot_freq': 5000,
        'validation_freq': 2000,
    }
}

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

new_roads = []
# Load and preprocess roads
roads = np.load(cnn_config['data']['road_path'])  # [num, 199, 4]
# Interpolate to target_length
for i in range(len(roads)):
    new_roads.append(resample_trajectory(roads[i]))
new_roads = np.array(new_roads)
new_roads = new_roads.transpose(0, 2, 1)  # [num, 2, 200]
roads = torch.from_numpy(new_roads).float()

# Dataset
dataset = TensorDataset(roads)
loader = DataLoader(
    dataset,
    batch_size=cnn_config['training']['batch_size'],
    shuffle=True,
    num_workers=4 if cnn_config['data']['num_workers'] else 0,
    pin_memory=True
)

# Initialize CNN encoder
encoder = RoadEncoder(
    image_size=cnn_config['model']['image_size'],
    output_seq_len=cnn_config['model']['output_seq_len'],
    emb_dim=cnn_config['model']['emb_dim']
).to(device)

# Initialize decoder
decoder = nn.Sequential(
    nn.Conv1d(
        cnn_config['model']['emb_dim'],
        cnn_config['model']['decoder_channels'][1],
        kernel_size=cnn_config['model']['kernel_size'],
        stride=1,
        padding=2
    ),
    nn.ReLU(),
    nn.Conv1d(
        cnn_config['model']['decoder_channels'][1],
        cnn_config['model']['decoder_channels'][2],
        kernel_size=cnn_config['model']['kernel_size'],
        stride=1,
        padding=2
    ),
    nn.Upsample(
        size=cnn_config['model']['image_size'],
        mode='linear',
        align_corners=False
    )
).to(device)

# Optimizer
optimizer = torch.optim.Adam(
    list(encoder.parameters()) + list(decoder.parameters()),
    lr=cnn_config['training']['learning_rate']
)

# Training loop
global_step = 0
for epoch in range(cnn_config['training']['n_epochs']):
    for batch, (road,) in enumerate(loader):
        road = road.to(device)  # [batch_size, 2, 200]
        # Encode
        emb = encoder(road)  # [batch_size, 40, 128]
        emb = emb.transpose(1, 2)  # [batch_size, 128, 40]

        # Decode
        recon = decoder(emb)  # [batch_size, 2, 200]

        # Compute loss
        loss = F.mse_loss(recon, road)

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        global_step += 1

        # Logging
        if global_step % 100 == 0:
            print(f"Epoch {epoch}, Step {global_step}, Loss: {loss.item()}")

        # Validation
        if global_step % cnn_config['training']['validation_freq'] == 0:
            with torch.no_grad():
                val_loss = 0
                for val_batch, (val_road,) in enumerate(loader):
                    val_road = val_road.to(device)
                    val_emb = encoder(val_road)
                    val_emb = val_emb.transpose(1, 2)
                    val_recon = decoder(val_emb)
                    val_loss += F.mse_loss(val_recon, val_road).item()
                val_loss /= len(loader)
                print(f"Validation Loss at Step {global_step}: {val_loss}")

        # Snapshot
        if global_step % cnn_config['training']['snapshot_freq'] == 0:
            torch.save(encoder.state_dict(), f'cnn_road_encoder_step_{global_step}.pt')

    # Save model at end of epoch
    torch.save(encoder.state_dict(), 'cnn_road_encoder_pretrained.pt')

print("Pretraining completed. Final weights saved as 'cnn_road_encoder_pretrained.pt'")