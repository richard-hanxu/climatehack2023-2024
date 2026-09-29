import torch
from torch.fft import fft2
from torch import nn
import torch.nn.functional as F

from einops import rearrange, reduce, pack, unpack
from einops.layers.torch import Rearrange

from itertools import accumulate

from torch.nn.utils import weight_norm
from einops import rearrange, repeat

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)
    
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# class TCNN(nn.Module):
#     def __init__(self, input_len=12, 
#                        output_len=48, 
#                        image_latent=10,
#                        time_latent=10,
#                        temporal_latent=25,
#                        kernel_size=3,
#                        layers=4,
#                        **kwargs):
#         super().__init__()
        
#         # self.image_encoder = nn.Sequential(
#         #     Rearrange('b t (c h) w -> (b t) c h w', c=1),
#         #     ViT(image_size=128, patch_size=16, num_classes=image_latent, dim=1024, depth=6, heads=16, mlp_dim=2048, channels=1),
#         #     Rearrange('(b t) l -> b t l', t = 12)
#         # )
#         self.image_encoder = nn.Sequential(
#             Rearrange('b t (c h) w -> (b t) c h w', c=1),
#             # ViT(image_size=128, patch_size=16, num_classes=image_latent, dim=1024, depth=6, heads=16, mlp_dim=2048, channels=1),
#             nn.Flatten(),
#             nn.Linear(128*128, image_latent),
#             Rearrange('(b t) l -> b t l', t = 12)
#         )
#         self.time_encoder = nn.Linear(12 + 31 + 24, time_latent, bias=False)
#         self.temporal_encoder = TemporalConvNet(1 + time_latent + image_latent, [temporal_latent]*layers, kernel_size=kernel_size)
#         self.head = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(temporal_latent * input_len, 1)
#         )
#         self.latents = [time_latent, image_latent, 1]
#         self.total_latent = list(accumulate(self.latents, lambda x, y : x + y))
        
#         self.output_len = output_len
#         self.input_len = input_len

#     def forward(self, features, target, criterion):
#         pv, hrv, time = features # PV (B, T); HRV (B, T, H, W); TIME (B, L)
#         t_emb = self.time_encoder(time).unsqueeze(1) # (B, 1, l_t)
#         i_emb = self.image_encoder(hrv)
#         total_latent = torch.zeros((pv.shape[0], self.output_len + self.input_len, self.total_latent[-1]), dtype=pv.dtype, device=pv.device)
        
#         total_latent[:, :, :self.total_latent[0]] = t_emb # LATENT IS [TIME] + [IMAGE] + [PV]
#         total_latent[:, :self.input_len, self.total_latent[0]:self.total_latent[1]] = i_emb
#         total_latent[:, :self.input_len, self.total_latent[1]:] = pv.unsqueeze(-1)

#         loss = 0

#         cur_input = total_latent[:, :self.input_len]

#         for t in range(self.output_len):
#             hidden = self.temporal_encoder(cur_input.transpose(1, 2))
#             pv_new = self.head(hidden)
#             loss += criterion(pv_new.squeeze(), target[:, t].squeeze())
#             cur_input = torch.cat([cur_input[:, 1:], torch.cat([total_latent[:, [t + self.input_len], :-1], pv_new.unsqueeze(-1)], axis=-1)], axis=1) 
        
#         return loss / self.output_len

#     def predict(self, features):
#         pv, hrv, time = features # PV (B, T); HRV (B, T, H, W); TIME (B, L)
#         t_emb = self.time_encoder(time).unsqueeze(1) # (B, 1, l_t)
#         i_emb = self.image_encoder(hrv)
#         total_latent = torch.zeros((pv.shape[0], self.output_len + self.input_len, self.total_latent[-1]), dtype=pv.dtype, device=pv.device)
        
#         total_latent[:, :, :self.total_latent[0]] = t_emb # LATENT IS [TIME] + [IMAGE] + [PV]
#         total_latent[:, :self.input_len, self.total_latent[0]:self.total_latent[1]] = i_emb
#         total_latent[:, :self.input_len, self.total_latent[1]:] = pv.unsqueeze(-1)

#         prediction = torch.zeros((pv.shape[0], 0), dtype=pv.dtype, device=pv.device)

#         for t in range(self.output_len):
#             hidden = self.temporal_encoder(total_latent[:, t:t + self.input_len].transpose(1, 2))
#             pv_new = self.head(hidden)
#             prediction = torch.cat([prediction, pv_new], axis=-1)
#             total_latent[:, t + self.input_len, self.total_latent[1]:] = pv_new
        
#         return prediction


class TCNN(nn.Module):
    def __init__(self, input_len=12, 
                       output_len=48, 
                       image_latent=10,
                       time_latent=10,
                       temporal_latent=25,
                       kernel_size=3,
                       layers=4,
                       **kwargs):
        super().__init__()
        
        
        self.temporal_encoder = TemporalConvNet(1, [temporal_latent]*layers, kernel_size=kernel_size)
        self.head = nn.Sequential(
            nn.Linear(temporal_latent, 1),
            nn.ReLU()
        )
        self.latents = [time_latent, image_latent, 1]
        self.total_latent = list(accumulate(self.latents, lambda x, y : x + y))
        
        self.output_len = output_len
        self.input_len = input_len

    def forward(self, features, target, criterion):
        pv, hrv, time = features # PV (B, T); HRV (B, T, H, W); TIME (B, L)

        loss = 0

        cur_input = pv.unsqueeze(1)

        for t in range(self.output_len):
            hidden = self.temporal_encoder(cur_input)
            pv_new = self.head(hidden[:, :, -1])
            loss += criterion(pv_new.squeeze(), target[:, t].squeeze())
            cur_input = torch.cat([cur_input[:, :, 1:], pv_new.unsqueeze(1)], axis=-1) 

        return loss / self.output_len

    def predict(self, features):
        pv, hrv, time = features # PV (B, T); HRV (B, T, H, W); TIME (B, L)

        loss = 0

        cur_input = pv.unsqueeze(1)
        predictions = torch.zeros((pv.shape[0], 0), dtype=pv.dtype, device=pv.device)
        for t in range(self.output_len):
            hidden = self.temporal_encoder(cur_input)
            pv_new = self.head(hidden[:, :, -1])
            predictions = torch.cat([predictions, pv_new], axis=-1)
            cur_input = torch.cat([cur_input[:, :, 1:], pv_new.unsqueeze(1)], axis=-1) 

        return predictions