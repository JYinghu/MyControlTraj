'''
code derived from https://github.com/IcarusWizard/MAE
'''
import torch
import timm
import numpy as np

from einops import repeat, rearrange
from einops.layers.torch import Rearrange

from timm.models.layers import trunc_normal_
from timm.models.vision_transformer import Block
from torch import nn


def random_indexes(size : int):
    forward_indexes = np.arange(size)
    np.random.shuffle(forward_indexes)
    backward_indexes = np.argsort(forward_indexes)
    return forward_indexes, backward_indexes

def take_indexes(sequences, indexes):
    return torch.gather(sequences, 0, repeat(indexes, 't b -> t b c', c=sequences.shape[-1]))

class PatchShuffle(torch.nn.Module):
    def __init__(self, ratio) -> None:
        super().__init__()
        self.ratio = ratio

    def forward(self, patches : torch.Tensor):
        T, B, C = patches.shape
        remain_T = int(T * (1 - self.ratio))

        indexes = [random_indexes(T) for _ in range(B)]
        forward_indexes = torch.as_tensor(np.stack([i[0] for i in indexes], axis=-1), dtype=torch.long).to(patches.device)
        backward_indexes = torch.as_tensor(np.stack([i[1] for i in indexes], axis=-1), dtype=torch.long).to(patches.device)

        patches = take_indexes(patches, forward_indexes)
        patches = patches[:remain_T]

        return patches, forward_indexes, backward_indexes

class MAE_Encoder(torch.nn.Module):
    def __init__(self,
                 image_size=200,
                 patch_size=5,
                 emb_dim=192,
                 num_layer=12,
                 num_head=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size), 1, emb_dim))
        self.shuffle = PatchShuffle(mask_ratio)

        self.patchify = torch.nn.Conv1d(2, emb_dim, patch_size, patch_size)

        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])

        self.layer_norm = torch.nn.LayerNorm(emb_dim)

        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, img):
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c l-> l b c')
        patches = patches + self.pos_embedding

        patches, forward_indexes, backward_indexes = self.shuffle(patches)

        patches = torch.cat([self.cls_token.expand(-1, patches.shape[1], -1), patches], dim=0)
        patches = rearrange(patches, 't b c -> b t c')
        features = self.layer_norm(self.transformer(patches))
        features = rearrange(features, 'b t c -> t b c')

        return features, backward_indexes

class MAE_Decoder(torch.nn.Module):
    def __init__(self,
                 image_size=200,
                 patch_size=5,
                 emb_dim=192,
                 num_layer=4,
                 num_head=2,
                 ) -> None:
        super().__init__()

        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size) + 1, 1, emb_dim))

        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])

        self.head = torch.nn.Linear(emb_dim, 2 * patch_size)
        self.patch2img = Rearrange('h b (c p) -> b c (h p)', p=patch_size,  h=image_size//patch_size)

        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.mask_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, features, backward_indexes):
        T = features.shape[0]
        backward_indexes = torch.cat([torch.zeros(1, backward_indexes.shape[1]).to(backward_indexes), backward_indexes + 1], dim=0)
        features = torch.cat([features, self.mask_token.expand(backward_indexes.shape[0] - features.shape[0], features.shape[1], -1)], dim=0)
        features = take_indexes(features, backward_indexes)
        features = features + self.pos_embedding

        features = rearrange(features, 't b c -> b t c')
        features = self.transformer(features)
        features = rearrange(features, 'b t c -> t b c')
        features = features[1:] # remove global feature

        patches = self.head(features)
        mask = torch.zeros_like(patches)
        mask[T-1:] = 1
        mask = take_indexes(mask, backward_indexes[1:] - 1)
        img = self.patch2img(patches)
        mask = self.patch2img(mask)

        return img, mask

class MAE_ViT(torch.nn.Module):
    def __init__(self,
                 image_size=32,
                 patch_size=2,
                 emb_dim=192,
                 encoder_layer=12,
                 encoder_head=3,
                 decoder_layer=4,
                 decoder_head=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.encoder = MAE_Encoder(image_size, patch_size, emb_dim, encoder_layer, encoder_head, mask_ratio)
        self.decoder = MAE_Decoder(image_size, patch_size, emb_dim, decoder_layer, decoder_head)

    def reconstruct(self,img):
        patches = self.encoder.patchify(img)
        patches = rearrange(patches, 'b c l-> l b c')
        patches = patches + self.encoder.pos_embedding
        patches = torch.cat([self.encoder.cls_token.expand(-1, patches.shape[1], -1), patches], dim=0)
        patches = rearrange(patches, 't b c -> b t c')
        features = self.encoder.layer_norm(self.encoder.transformer(patches))
        features = rearrange(features, 'b t c -> t b c')


        features = features + self.decoder.pos_embedding
        features = rearrange(features, 't b c -> b t c')
        features = self.decoder.transformer(features)
        features = rearrange(features, 'b t c -> t b c')
        features = features[1:] # remove global feature

        patches = self.decoder.head(features)
        img = self.decoder.patch2img(patches)

        return img

    def forward(self, img):
        features, backward_indexes = self.encoder(img)
        predicted_img, mask = self.decoder(features,  backward_indexes)
        return predicted_img, mask

'''
# cnn
class CNNRoadEncoder(nn.Module):
    """
    CNN-based road encoder to embed road sequences into a latent representation.
    Replaces MAE_ViT for simpler road embedding in ControlTraj.
    """

    def __init__(self, image_size=200, output_seq_len=40, emb_dim=128):
        """
        :param image_size: Length of the input road sequence (e.g., 200).
        :param output_seq_len: Desired output sequence length (e.g., 40).
        :param emb_dim: Embedding dimension (e.g., 128).
        """
        super().__init__()

        # Define CNN layers
        self.conv_layers = nn.Sequential(
            # Layer 1: Conv1d, increase channels, reduce length slightly
            nn.Conv1d(in_channels=2, out_channels=32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            # Layer 2: Conv1d, further increase channels
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # Layer 3: Conv1d, reduce length to ~40
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            # Layer 4: Conv1d, fine-tune length and channels
            nn.Conv1d(128, emb_dim, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(),
        )

        # Adaptive pooling to ensure exact output_seq_len
        self.pool = nn.AdaptiveAvgPool1d(output_seq_len)

    def forward(self, img):
        """
        :param img: Input road sequence, shape [batch_size, 2, image_size] (e.g., [64, 2, 200]).
        :return: Road embedding, shape [batch_size, output_seq_len, emb_dim] (e.g., [64, 40, 128]).
        """
        # Apply CNN layers
        x = self.conv_layers(img)  # [batch_size, emb_dim, ~L]

        # Adaptive pooling to ensure output_seq_len
        x = self.pool(x)  # [batch_size, emb_dim, output_seq_len]

        # Rearrange to [batch_size, output_seq_len, emb_dim]
        x = rearrange(x, 'b c t -> b t c')

        return x
'''

# For compatibility with original code
class RoadEncoder(nn.Module):
    def __init__(self, image_size=200, output_seq_len=40, emb_dim=128):
        super().__init__()
        self.encoder = MAE_ViT(image_size, output_seq_len, emb_dim) # cnn

    def forward(self, img):
        return self.encoder(img)
