import torch
import torch.nn as nn
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.models.swin_transformer import SwinTransformer
from einops import rearrange
# from convlstm import ConvLSTM, ConvGRU
from axial_attention import AxialAttention, AxialPositionalEmbedding

##### CONVLSTM
"""Originally adapted from https://github.com/aserdega/convlstmgru, MIT License Andriy Serdega"""
from typing import Any, List, Optional
from torch import Tensor

class ConvLSTMCell(nn.Module):
    """ConvLSTM Cell"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size: int,
        bias=True,
        activation=torch.tanh,
        batchnorm=False,
    ):
        """
        ConLSTM Cell

        Args:
            input_dim: Number of input channels
            hidden_dim: Number of hidden channels
            kernel_size: Kernel size
            bias: Whether to add bias
            activation: Activation to use
            batchnorm: Whether to use batch norm
        """
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.padding = kernel_size // 2, kernel_size // 2
        self.bias = bias
        self.activation = activation
        self.batchnorm = batchnorm

        self.conv = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=4 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

        self.reset_parameters()

    def forward(self, x: torch.Tensor, prev_state: list) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute forward pass

        Args:
            x: Input tensor of [Batch, Channel, Height, Width]
            prev_state: Previous hidden state

        Returns:
            The new hidden state and output
        """
        h_prev, c_prev = prev_state

        combined = torch.cat((x, h_prev), dim=1)  # concatenate along channel axis
        combined_conv = self.conv(combined)

        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)

        g = self.activation(cc_g)
        c_cur = f * c_prev + i * g

        o = torch.sigmoid(cc_o)

        h_cur = o * self.activation(c_cur)

        return h_cur, c_cur

    def init_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Initializes the hidden state
        Args:
            x: Input tensor to initialize for

        Returns:
            Tuple containing the hidden states
        """
        state = (
            torch.zeros(x.size()[0], self.hidden_dim, x.size()[3], x.size()[4]),
            torch.zeros(x.size()[0], self.hidden_dim, x.size()[3], x.size()[4]),
        )
        state = (state[0].type_as(x), state[1].type_as(x))
        return state

    def reset_parameters(self) -> None:
        """Resets parameters"""
        nn.init.xavier_uniform_(self.conv.weight, gain=nn.init.calculate_gain("tanh"))
        self.conv.bias.data.zero_()

        if self.batchnorm:
            self.bn1.reset_parameters()
            self.bn2.reset_parameters()


class ConvLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernel_size: int,
        num_layers: int,
        bias=True,
        activation=torch.tanh,
        batchnorm=False,
    ):
        """
        ConvLSTM module

        Args:
            input_dim: Input dimension size
            hidden_dim: Hidden dimension size
            kernel_size: Kernel size
            num_layers: Number of layers
            bias: Whether to add bias
            activation: Activation function
            batchnorm: Whether to use batch norm
        """
        super(ConvLSTM, self).__init__()
        self.output_channels = hidden_dim
        # Make sure that both `kernel_size` and `hidden_dim` are lists having len == num_layers
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        activation = self._extend_for_multilayer(activation, num_layers)

        if not len(kernel_size) == len(hidden_dim) == len(activation) == num_layers:
            raise ValueError("Inconsistent list length.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = True
        self.bias = bias

        cell_list = []
        for i in range(0, self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]

            cell_list.append(
                ConvLSTMCell(
                    input_dim=cur_input_dim,
                    hidden_dim=self.hidden_dim[i],
                    kernel_size=self.kernel_size[i],
                    bias=self.bias,
                    activation=activation[i],
                    batchnorm=batchnorm,
                )
            )

        self.cell_list = nn.ModuleList(cell_list)

        self.reset_parameters()

    def forward(
        self, x: torch.Tensor, hidden_state: Optional[list] = None
    ) -> tuple[Tensor, list[tuple[Any, Any]]]:
        """
        Computes the output of the ConvLSTM

        Args:
            x: Input Tensor of shape [Batch, Time, Channel, Width, Height]
            hidden_state: List of hidden states to use, if none passed, it will be generated

        Returns:
            The layer output and list of last states
        """
        cur_layer_input = torch.unbind(x, dim=int(self.batch_first))

        if not hidden_state:
            hidden_state = self.get_init_states(x)

        seq_len = len(cur_layer_input)

        last_state_list = []

        for layer_idx in range(self.num_layers):
            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](x=cur_layer_input[t], prev_state=[h, c])
                output_inner.append(h)

            cur_layer_input = output_inner
            last_state_list.append((h, c))

        layer_output = torch.stack(output_inner, dim=int(self.batch_first))

        return layer_output, last_state_list

    def reset_parameters(self) -> None:
        """
        Reset parameters
        """
        for c in self.cell_list:
            c.reset_parameters()

    def get_init_states(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Constructs the initial hidden states

        Args:
            x: Tensor to use for constructing state

        Returns:
            The initial hidden states for all the layers in the network
        """
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(x))
        return init_states

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        """
        Extends a parameter for multiple layers

        Args:
            param: Parameter to copy
            num_layers: Number of layers

        Returns:
            The extended parameter
        """
        if not isinstance(param, list):
            param = [param] * num_layers
        return param

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRUCell(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        kernel_size=(3, 3),
        bias=True,
        activation=torch.tanh,
        batchnorm=False,
    ):
        """
        Initialize ConvGRU cell.
        Parameters
        ----------
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = (
            kernel_size if isinstance(kernel_size, (tuple, list)) else [kernel_size] * 2
        )
        self.padding = self.kernel_size[0] // 2, self.kernel_size[1] // 2
        self.bias = bias
        self.activation = activation
        self.batchnorm = batchnorm

        self.conv_zr = nn.Conv2d(
            in_channels=self.input_dim + self.hidden_dim,
            out_channels=2 * self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

        self.conv_h1 = nn.Conv2d(
            in_channels=self.input_dim,
            out_channels=self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

        self.conv_h2 = nn.Conv2d(
            in_channels=self.hidden_dim,
            out_channels=self.hidden_dim,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.bias,
        )

        self.reset_parameters()

    def forward(self, input, h_prev=None):
        # init hidden on forward
        if h_prev is None:
            h_prev = self.init_hidden(input)

        combined = torch.cat((input, h_prev), dim=1)  # concatenate along channel axis

        combined_conv = torch.sigmoid(self.conv_zr(combined))

        z, r = torch.split(combined_conv, self.hidden_dim, dim=1)

        h_ = self.activation(self.conv_h1(input) + r * self.conv_h2(h_prev))

        h_cur = (1 - z) * h_ + z * h_prev

        return h_cur

    def init_hidden(self, input):
        bs, ch, h, w = input.shape
        return one_param(self).new_zeros(bs, self.hidden_dim, h, w)

    def reset_parameters(self):
        # self.conv.reset_parameters()
        nn.init.xavier_uniform_(self.conv_zr.weight, gain=nn.init.calculate_gain("tanh"))
        self.conv_zr.bias.data.zero_()
        nn.init.xavier_uniform_(self.conv_h1.weight, gain=nn.init.calculate_gain("tanh"))
        self.conv_h1.bias.data.zero_()
        nn.init.xavier_uniform_(self.conv_h2.weight, gain=nn.init.calculate_gain("tanh"))
        self.conv_h2.bias.data.zero_()

        if self.batchnorm:
            self.bn1.reset_parameters()
            self.bn2.reset_parameters()


def one_param(m):
    "First parameter in `m`"
    return next(m.parameters())


def dropout_mask(x, sz, p):
    "Return a dropout mask of the same type as `x`, size `sz`, with probability `p` to cancel an element."
    return x.new_empty(*sz).bernoulli_(1 - p).div_(1 - p)


class RNNDropout(nn.Module):
    "Dropout with probability `p` that is consistent on the seq_len dimension."

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        return x * dropout_mask(x.data, (x.size(0), 1, *x.shape[2:]), self.p)


class ConvGRU(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        kernel_size,
        n_layers,
        batch_first=True,
        bias=True,
        activation=F.tanh,
        input_p=0.2,
        hidden_p=0.1,
        batchnorm=False,
    ):
        super(ConvGRU, self).__init__()

        self._check_kernel_size_consistency(kernel_size)

        # Make sure that both `kernel_size` and `hidden_dim` are lists having len == num_layers
        kernel_size = self._extend_for_multilayer(kernel_size, n_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, n_layers)
        activation = self._extend_for_multilayer(activation, n_layers)

        if not len(kernel_size) == len(hidden_dim) == len(activation) == n_layers:
            raise ValueError("Inconsistent list length.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.batch_first = batch_first
        self.bias = bias
        self.input_p = input_p
        self.hidden_p = hidden_p

        cell_list = []
        for i in range(self.n_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]

            cell_list.append(
                ConvGRUCell(
                    input_dim=cur_input_dim,
                    hidden_dim=self.hidden_dim[i],
                    kernel_size=self.kernel_size[i],
                    bias=self.bias,
                    activation=activation[i],
                    batchnorm=batchnorm,
                )
            )

        self.cell_list = nn.ModuleList(cell_list)
        self.input_dp = RNNDropout(input_p)
        self.hidden_dps = nn.ModuleList([nn.Dropout(hidden_p) for l in range(n_layers)])
        self.reset_parameters()

    def __repr__(self):
        s = f"ConvGru(in={self.input_dim}, out={self.hidden_dim[0]}, ks={self.kernel_size[0]}, "
        s += f"n_layers={self.n_layers}, input_p={self.input_p}, hidden_p={self.hidden_p})"
        return s

    def forward(self, input, hidden_state=None):
        """
        Parameters
        ----------
        input_tensor:
            5-D Tensor either of shape (t, b, c, h, w) or (b, t, c, h, w)
        hidden_state:
        Returns
        -------
        last_state_list, layer_output
        """
        input = self.input_dp(input)
        cur_layer_input = torch.unbind(input, dim=int(self.batch_first))

        if hidden_state is None:
            hidden_state = self.get_init_states(cur_layer_input[0])

        seq_len = len(cur_layer_input)

        last_state_list = []

        for l, (gru_cell, hid_dp) in enumerate(zip(self.cell_list, self.hidden_dps)):
            h = hidden_state[l]
            output_inner = []
            for t in range(seq_len):
                h = gru_cell(input=cur_layer_input[t], h_prev=h)
                output_inner.append(h)

            cur_layer_input = torch.stack(output_inner)  # list to array
            if l != self.n_layers:
                cur_layer_input = hid_dp(cur_layer_input)
            last_state_list.append(h)

        layer_output = torch.stack(output_inner, dim=int(self.batch_first))
        last_state_list = torch.stack(last_state_list, dim=0)
        return layer_output, last_state_list

    def reset_parameters(self):
        for c in self.cell_list:
            c.reset_parameters()

    def get_init_states(self, input):
        init_states = []
        for gru_cell in self.cell_list:
            init_states.append(gru_cell.init_hidden(input))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (
            isinstance(kernel_size, tuple)
            or (
                isinstance(kernel_size, list)
                and all([isinstance(elem, tuple) for elem in kernel_size])
            )
        ):
            raise ValueError("`kernel_size` must be tuple or list of tuples")

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param

#########################################
#       Improve this basic model!       #
#########################################

def feat2image(x, target_size=(128, 128)):
    "This idea comes from MetNet"
    x = x.transpose(1, 2)
    return x.unsqueeze(-1).unsqueeze(-1) * x.new_ones(1, 1, 1, *target_size)

class MetNet (nn.Module):
    def __init__(self, act=True, **kwargs):
        super().__init__()
        self.spatial_sampler = nn.Sequential(
            nn.Conv2d(13, 160, 3, padding=1),
            nn.MaxPool2d(2),
            nn.Conv2d(160, 256, 3, padding=1),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.MaxPool2d(2)
        )
        self.temporal_encoder = ConvGRU(256, 384, (3, 3), 1)
        self.pos_emb = AxialPositionalEmbedding(
            dim = 384,
            shape = (32, 32)
        )
        self.attn = nn.Sequential(*[AxialAttention(
            dim = 384,               
            dim_index = 1,         
            heads = 16,             
            num_dimensions = 2,    
        ) for _ in range(2)])
        self.head = nn.Conv2d(384, 48, kernel_size=1)
        self.pool = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(32*32, 1)
        )
        self.act = nn.Sigmoid() if act else nn.Identity()
        self.bn = nn.BatchNorm2d(13)

    def forward(self, features):
        pv, hrv, nonhrv = features
        total = torch.cat([rearrange(feat2image(pv[..., None]), 'b c t h w -> b t h w c'), hrv[..., None], nonhrv], axis=-1)
        total = rearrange(total, 'b t h w c -> (b t) c h w')
        total = self.bn(total)
        total = self.spatial_sampler(total)
        total = rearrange(total, '(b t) c h w -> b t c h w', t = 12)
        total = self.temporal_encoder(total)[1][-1]
        total = self.attn(self.pos_emb(total))
        return self.act(self.pool(self.head(total)).squeeze(-1).squeeze(-1))


def normalize(features):
    pv, hrv = features
    hrv -=  0.12345262794143716
    hrv /= 0.12807617238486613
    # pv -= 0.09704307592454683
    # pv /= 0.17359400711040132
    return pv, hrv

class ViTModel(torch.nn.Module):
    def __init__(self, hidden_dim=3000, encoder_hidden=768*4, mlp_hidden=3000, n_heads=12, n_layers=8, act=True, use_satellite_nonhrv=False, **kwargs) -> None:
        super().__init__()

        self.model = VisionTransformer(128, 16, n_layers, n_heads, encoder_hidden, mlp_hidden, num_classes=hidden_dim)
        self.model.conv_proj = nn.Conv2d(24, encoder_hidden, kernel_size=16, stride=16)
        # print(use_satellite_hrv)
        if use_satellite_nonhrv:
            self.downsampler = nn.Conv2d(12*13, 24, 3, padding=1)
        self.nonhrv = use_satellite_nonhrv
        # self.linear1 = nn.Linear(hidden_dim, 48)
        # self.act = nn.Sigmoid() if act else nn.Identity()

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 1000),
            nn.ReLU(),
            nn.Linear(1000, 48),
            nn.Sigmoid() if act else nn.Identity()
        )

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
        x = self.head(x)
        return x


class ViTModelConv(torch.nn.Module):
    def __init__(self, hidden_dim=3000, encoder_hidden=768*4, mlp_hidden=3000, n_heads=12, n_layers=8, act=True, use_satellite_nonhrv=False, **kwargs) -> None:
        super().__init__()

        self.model = VisionTransformer(128, 16, n_layers, n_heads, encoder_hidden, mlp_hidden, num_classes=12)
        self.model.conv_proj = nn.Conv2d(12, encoder_hidden, kernel_size=16, stride=16)
        # self.linear1 = nn.Linear(hidden_dim, 48)
        # self.act = nn.Sigmoid() if act else nn.Identity()
        
        self.head = nn.Sequential(
            nn.Conv1d(2, 4, 5, padding='same'),
            nn.ReLU(),
            nn.Conv1d(4, 4, 5, padding='same'),
            nn.Conv1d(4, 4, 5, padding='same'),
            nn.Conv1d(4, 4, 5, padding='same'),
            nn.Flatten(),
            nn.Sigmoid() if act else nn.Identity()
        )

        self.bn = nn.BatchNorm2d(12)
        # self.bn_pv = nn.LayerNorm(12)

    def forward(self, features):
        # pv, hrv = normalize(features)
        pv, hrv = features
        hrv = self.bn(hrv)
        hrv_ts = self.model(hrv)
        ts_data = torch.stack([pv, hrv_ts], dim=1)
        return self.head(ts_data)

class SwinModel(torch.nn.Module):
    def __init__(self, s_patch_size=4, 
                        s_embed_dim = 96, 
                        s_depths=[2, 2, 18, 2], 
                        s_num_heads = [3, 6, 12, 24], 
                        s_window_size = 7, 
                        stochastic_depth_prob=0.3, 
                        hidden_dim = 1000, 
                        **kwargs):
        super().__init__()
        
        self.model = SwinTransformer(patch_size = [s_patch_size]*2, 
                                     embed_dim = s_embed_dim, 
                                     depths = s_depths, 
                                     num_heads = s_num_heads, 
                                     window_size=[s_window_size] * 2, 
                                     stochastic_depth_prob=stochastic_depth_prob, 
                                     num_classes = hidden_dim)
        self.model.features[0][0] = nn.Conv2d(12, s_embed_dim, kernel_size=(s_patch_size,)*2, stride=(s_patch_size,)*2) 
        self.linear1 = nn.Linear(hidden_dim + 12, 48)

    def forward(self, features):
        pv, hrv = features
        x = self.model(hrv)
        x = torch.concat((x, pv), dim=-1)
        x = torch.sigmoid(self.linear1(x))
        return x

from einops import rearrange    
from torchvision.ops import Conv2dNormActivation

class LSTMEncoder(nn.Module):
    def __init__(self, channels=[2, 2, 4, 8], kernels=[3, 3, 3, 3]):
        super().__init__()
        channels = [1] + channels
        self.image_encoder = nn.Sequential(*[Conv2dNormActivation(c1, c2, kernel_size=k, padding=k // 2, stride=2) for c1, c2, k in zip(channels[:-1], channels[1:], kernels)], nn.Flatten())
        self.hidden_size = channels[-1] * (1 << (14 - 2 * len(kernels))) + 1
        self.lstm_cell = nn.LSTM(self.hidden_size, self.hidden_size, batch_first=True)

    def forward(self, features):
        pv, hrv = features # (B, T), (B, T, H, W)
        pv = pv.unsqueeze(-1)
        hrv = rearrange(hrv, 'b (t c) h w -> (b t) c h w', c = 1)
        encoded_hrv = rearrange(self.image_encoder(hrv), '(b t) c -> b t c', t = 12)
        inp = torch.cat([pv, encoded_hrv], axis=-1)
        _, tup = self.lstm_cell(inp)
        return tup # (hidden, cell)
        
class LSTMDecoder(nn.Module):
    def __init__(self, hidden_size, out_size=None):
        super().__init__()
        out_size = out_size or hidden_size
        self.lstm_cell = nn.LSTM(hidden_size, out_size, batch_first=True)
        self.proj_out = nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())
        self.proj_in = nn.Linear(out_size, hidden_size)
        self.hidden_size = hidden_size
    
    def forward(self, tup, target, criterion):
        batch_size = target.shape[0]
        inp = torch.zeros((batch_size, 1, self.hidden_size), device=target.device)
        loss = 0
        for i in range(48):
            out, tup = self.lstm_cell(inp, tup)
            loss += criterion(self.proj_out(out).squeeze(), target[:, i].squeeze())
            inp = self.proj_in(out)
        return loss / 48

    def predict(self, tup):
        batch_size = tup[0].shape[1]
        device = tup[0].device
        inp = torch.zeros((batch_size, 1, self.hidden_size), device=device)
        output = torch.zeros((batch_size, 0), device=device)
        for _ in range(48):
            out, tup = self.lstm_cell(inp, tup) # B 1 D
            output = torch.cat([output, self.proj_out(out).squeeze(-1)], axis=-1)
            inp = self.proj_in(out)
        return output

class BaseLSTM(nn.Module):
    def __init__(self, channels=[2, 2, 4, 8], kernels=[3, 3, 3, 3], out_size = None, **kwargs):
        super().__init__()
        self.encoder = LSTMEncoder(channels=channels, kernels=kernels)
        self.decoder = LSTMDecoder(self.encoder.hidden_size, out_size = None)

    def forward(self, features, targets, criterion):
        tup = self.encoder(features)
        return self.decoder(tup, targets, criterion)
    
    def predict(self, features):
        tup = self.encoder(features)
        return self.decoder.predict(tup)
        

# class Model(torch.nn.Module):
#     def __init__(self, channels = [12*13, 12*13*2, 12*13*2, 12*13*2], kernels = [3, 3, 3, 3], **kwargs) -> None:
#         super().__init__()
#         channels = [12*13] + channels
#         self.conv_layers = nn.Sequential(
#             *sum(([Conv2dNormActivation(c1, c2, kernel_size=k, padding=1), nn.MaxPool2d(2)] for c1, c2, k in zip(channels[:-1], channels[1:], kernels)), start=[])
#         )

#         hidden_dim = channels[-1] * (1 << (14 - 2*len(kernels)))

#         # self.model = VisionTransformer(128, 16, 5, 5, encoder_hidden, mlp_hidden, num_classes=hidden_dim)
#         # self.model.conv_proj = nn.Conv2d(12, encoder_hidden, kernel_size=16, stride=16)
        
#         self.linear1 = nn.Linear(hidden_dim, 48)
#         # self.linear1 = nn.Linear(hidden_dim + 12, 48)
        
#         self.flatten = nn.Flatten()
#         self.pool = nn.MaxPool2d(2)  
#         # self.bn = nn.BatchNorm2d(12*13)

#     def forward(self, features):
#         pv, hrv, nonhrv = features
#         total = torch.cat([rearrange(feat2image(pv[..., None]), 'b c t h w -> b t h w c'), hrv[..., None], nonhrv], axis=-1)
#         total = rearrange(total, 'b t h w c -> b (t c) h w')
#         # total = self.bn(total)

#         x = self.conv_layers(total)
#         x = self.flatten(x)
#         # x = self.model(hrv)
#         # print(x.shape)
#         x = torch.sigmoid(self.linear1(x))

#         return x

class Model(torch.nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=12, out_channels=24, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=24, out_channels=48, kernel_size=3)
        self.conv3 = nn.Conv2d(in_channels=48, out_channels=96, kernel_size=3)
        self.conv4 = nn.Conv2d(in_channels=96, out_channels=192, kernel_size=3)

        self.pool = nn.MaxPool2d(kernel_size=2)
        self.flatten = nn.Flatten()

        self.linear1 = nn.Linear(6924, 48)

    def forward(self, features):
        pv, hrv = features
        x = torch.relu(self.pool(self.conv1(hrv)))
        x = torch.relu(self.pool(self.conv2(x)))
        x = torch.relu(self.pool(self.conv3(x)))
        x = torch.relu(self.pool(self.conv4(x)))

        x = self.flatten(x)
        x = torch.concat((x, pv), dim=-1)

        x = torch.sigmoid(self.linear1(x))

        return x

class WeatherModel(nn.Module):
    def __init__(self, in_channels=38, batch_norm=True, act=True, **kwargs):
        super().__init__()
        self.model = VisionTransformer(128, 16, 12, 12, 768, 3072, num_classes=1)
        self.model.conv_proj = nn.Conv2d(in_channels, 768, kernel_size=16, stride=16)
        self.bn = nn.Identity() if not batch_norm else nn.BatchNorm2d(in_channels)
        self.act = nn.Sigmoid() if act else nn.Identity()

    def forward(self, x):
        x, = x
        x = self.bn(x)
        return self.act(self.model(x))[:, 0]

class CNNWeatherModel(nn.Module):
    def __init__(self, channels=[72, 144, 288, 288], kernels=[3, 3, 3, 3], batch_norm=True, fc_layers = [], in_channels=38, **kwargs):
        super().__init__()
        channels = [in_channels] + channels
        self.model = nn.Sequential(*sum(([Conv2dNormActivation(c1, c2, kernel_size=k, padding=1), nn.MaxPool2d(2)] for c1, c2, k in zip(channels[:-1], channels[1:], kernels)), start=[]), nn.Flatten())
        self.hidden_size = channels[-1] * (1 << (14 - 2 * len(kernels)))
        self.bn = nn.Identity() if not batch_norm else nn.BatchNorm2d(in_channels)
        fc_layers = [self.hidden_size] + fc_layers + [1]
        self.head = nn.Sequential(*sum([[nn.Linear(l1, l2), nn.ReLU()] for l1, l2 in zip(fc_layers[:-1], fc_layers[1:])], start=[]))

    def forward(self, x):
        x = x[0]
        x = self.bn(x)
        x = self.model(x)
        return self.head(x)[:, 0]
