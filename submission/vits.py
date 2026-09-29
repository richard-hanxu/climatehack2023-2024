import torch
import torch.nn as nn
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.models.swin_transformer import SwinTransformer
from einops import rearrange
# from convlstm import ConvLSTM, ConvGRU
from axial_attention import AxialAttention, AxialPositionalEmbedding
from torch.nn.utils import weight_norm
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from collections import namedtuple
from packaging import version

import torch.nn.functional as F

# constants

Config = namedtuple('FlashAttentionConfig', ['enable_flash', 'enable_math', 'enable_mem_efficient'])

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def posemb_sincos_2d(patches, temperature = 10000, dtype = torch.float32):
    _, h, w, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    y, x = torch.meshgrid(torch.arange(h, device = device), torch.arange(w, device = device), indexing = 'ij')
    assert (dim % 4) == 0, 'feature dimension must be multiple of 4 for sincos emb'
    omega = torch.arange(dim // 4, device = device) / (dim // 4 - 1)
    omega = 1. / (temperature ** omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :] 
    pe = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim = 1)
    return pe.type(dtype)

# main class

class Attend(nn.Module):
    def __init__(self, use_flash = False):
        super().__init__()
        self.use_flash = use_flash
        assert not (use_flash and version.parse(torch.__version__) < version.parse('2.0.0')), 'in order to use flash attention, you must be using pytorch 2.0 or above'

        # determine efficient attention configs for cuda and cpu

        self.cpu_config = Config(True, True, True)
        self.cuda_config = None

        if not torch.cuda.is_available() or not use_flash:
            return

        device_properties = torch.cuda.get_device_properties(torch.device('cuda'))

        if device_properties.major == 8 and device_properties.minor == 0:
            self.cuda_config = Config(True, False, False)
        else:
            self.cuda_config = Config(False, True, True)

    def flash_attn(self, q, k, v):
        config = self.cuda_config if q.is_cuda else self.cpu_config

        # flash attention - https://arxiv.org/abs/2205.14135
        
        with torch.backends.cuda.sdp_kernel(**config._asdict()):
            out = F.scaled_dot_product_attention(q, k, v)

        return out

    def forward(self, q, k, v):
        n, device, scale = q.shape[-2], q.device, q.shape[-1] ** -0.5

        if self.use_flash:
            return self.flash_attn(q, k, v)

        # similarity

        sim = einsum("b h i d, b j d -> b h i j", q, k) * scale

        # attention

        attn = sim.softmax(dim=-1)

        # aggregate values

        out = einsum("b h i j, b j d -> b h i d", attn, v)

        return out

# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, use_flash = True):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.attend = Attend(use_flash = use_flash)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Linear(inner_dim, dim, bias = False)

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        out = self.attend(q, k, v)

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, use_flash):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, use_flash = use_flash),
                FeedForward(dim, mlp_dim)
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

class SimpleViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels = 3, dim_head = 64, use_flash = True):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b h w (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, use_flash)

        self.to_latent = nn.Identity()
        self.linear_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        *_, h, w, dtype = *img.shape, img.dtype

        x = self.to_patch_embedding(img)
        pe = posemb_sincos_2d(x)
        x = rearrange(x, 'b ... d -> b (...) d') + pe

        x = self.transformer(x)
        x = x.mean(dim = 1)

        x = self.to_latent(x)
        return self.linear_head(x)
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

def normalize(features):
    pv, hrv = features
    hrv -= 0.12345262794143716
    hrv /= 0.12807617238486613
    # pv -= 0.09704307592454683
    # pv /= 0.17359400711040132
    return pv, hrv

class ViTModel(torch.nn.Module):
    def __init__(self, hidden_dim=3000, encoder_hidden=768*4, mlp_hidden=3000, n_heads=12, n_layers=8, act=True, use_satellite_nonhrv=False, **kwargs) -> None:
        super().__init__()

        self.model = nn.Sequential(
            Rearrange('b (t c) h w -> (b t) c h w', c = 1),
            SimpleViT(image_size = 128, 
                            frames = 12, 
                            image_patch_size = 16, 
                            frame_patch_size = 2, 
                            num_classes = 12,
                            dim = 1024,
                            depth = 6,
                            heads = 8,
                            mlp_dim = 2048,
                            channels=1),
            Rearrange('(b t) l -> b t l', t = 12)
        )
        # print(use_satellite_hrv)
        if use_satellite_nonhrv:
            self.downsampler = nn.Conv2d(12*13, 24, 3, padding=1)
        self.nonhrv = use_satellite_nonhrv
        self.linear1 = nn.Linear(hidden_dim, 48)
        self.act = nn.Sigmoid() if act else nn.Identity()

        # self.head = nn.Sequential(
        #     nn.Linear(hidden_dim, 1000),
        #     nn.ReLU(),
        #     nn.Linear(1000, 48),
        #     nn.Sigmoid() if act else nn.Identity()
        # )

        # self.bn = nn.BatchNorm2d(12)
        # self.bn_pv = nn.LayerNorm(12)

    def forward(self, features):
        if self.nonhrv:
            pv, hrv, nonhrv = features
            total = torch.cat([rearrange(feat2image(pv[..., None]), 'b c t h w -> b t h w c'), hrv[..., None], nonhrv], axis=-1)
            total = rearrange(total, 'b t h w c -> b (t c) h w')
            # total = self.bn(total)
            total = self.downsampler(total)
        else:
            pv, hrv = normalize(features)
            # pv = self.bn_pv(pv)
            # hrv = self.bn(hrv)
            total = torch.cat([rearrange(feat2image(pv[..., None]), 'b c t h w -> b t h w c'), hrv[..., None]], axis=-1)
            total = rearrange(total, 'b t h w c -> b (t c) h w')
        # nonhrv = rearrange(nonhrv, 'b t h w c -> b (t c) h w')
        # hrv = torch.cat([nonhrv, hrv], axis=1)
        # x = self.flatten(x)
        x = self.model(total)
        # print(x.shape)
        # x = self.head(x)
        x = self.act(self.linear1(x))
        return x

class ViTModelConv(torch.nn.Module):
    def __init__(self, hidden_dim=3000, 
                       encoder_hidden=768*4, 
                       mlp_hidden=3000, 
                       n_heads=12, 
                       n_layers=8, 
                       act=True, 
                       use_satellite_nonhrv=False, 
                       return_time=False,
                       time_emb_dim = 10,
                       use_transformer = False,
                       depth=8,
                       image_emb_dim=64,
                       model_diff=False,
                       **kwargs) -> None:
        super().__init__()

        if use_transformer:
            self.model = nn.Sequential(
                    Rearrange('b c t h w -> (b t) c h w', c = 1),
                    SimpleViT(image_size = 128, 
                                patch_size = 16, 
                                num_classes = image_emb_dim,
                                dim = 1024,
                                depth = 6,
                                heads = 16,
                                mlp_dim = 2048,
                                channels=1),
                    Rearrange('(b t) l -> b t l', t = 12)
                )
        else:
            self.model = nn.Sequential(
                Rearrange('b c t h w -> (b t) c h w'),
                nn.Conv2d(1, 32, 3, padding=1),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.Conv2d(64, image_emb_dim, 3, padding=1),
                nn.Conv2d(image_emb_dim, image_emb_dim, 3, padding=1),
                nn.MaxPool2d(2),
                nn.Conv2d(image_emb_dim, image_emb_dim, 3, padding=1),
                nn.AvgPool2d(32),
                nn.Flatten(),
                Rearrange('(b t) l -> b t l', t = 12)
            )
        # self.linear1 = nn.Linear(hidden_dim, 48)
        # self.act = nn.Sigmoid() if act else nn.Identity()
        self.head = TemporalConvNet(1 + image_emb_dim + (return_time * time_emb_dim), [25]*depth, kernel_size=3)
        # self.bn = nn.BatchNorm2d(12)
        self.proj_out = nn.Sequential(nn.Linear(25, 4), nn.Flatten())
        self.return_time = return_time
        if return_time:
            self.time_emb = nn.Linear(12 + 31 + 24, time_emb_dim, bias=False)
        # self.bn_pv = nn.LayerNorm(12)
        self.use_transformer = use_transformer
        self.model_differences = model_diff

    def forward(self, features):
        if self.return_time:
            pv, hrv, time = features
            # print(time.sum(axis=-1))
            emb_t = self.time_emb(time)[..., None].repeat(1, 1, 12)
        else:
            pv, hrv = features
        # pv, hrv = normalize((pv, hrv))
        # pv, hrv = features
        # hrv = torch.zeros_like(hrv)
        # hrv = self.bn(hrv)
        hrv_ts = self.model(hrv.unsqueeze(1))
        # print(hrv_ts.shape)
        ts_data = torch.cat([pv.unsqueeze(-1), hrv_ts], dim=-1).transpose(1, 2)
        if self.return_time:
            ts_data = torch.cat([ts_data, emb_t], dim=1)
        ts_data = self.head(ts_data)
        ts_data = ts_data.transpose(-1, -2)
        if self.model_differences:
            return torch.cumsum(self.proj_out(ts_data), 1) + pv[:, [-1]]
        return self.proj_out(ts_data)