import torch
import torch.nn as nn

from typing import Optional

class _ConvBlock(nn.Module):
    def __init__(self, input_ch: int, 
                 output_ch: int, 
                 kernel_size: int = 3, 
                 stride: int = 1,
                 padding: int = 1, 
                 use_bias: bool = False, 
                 use_batch_norm: bool = False, 
                 use_nonlinearity: bool = True,
                 downsample: Optional[int] = None):
        super(_ConvBlock, self).__init__()

        # Handle downsampling
        # assert downsample > 0, f"Downsampling must be positive integer, but is {downsample}"
        self.downsample = downsample

        if self.downsample:
            conv_params = dict(kernel_size=self.downsample, stride=self.downsample, padding=0)
        else:
            conv_params = dict(kernel_size=kernel_size, stride=stride, padding=padding)

        self.use_bias = use_bias
        self.conv = nn.Conv2d(in_channels=input_ch, out_channels=output_ch, **conv_params, bias=use_bias)
        self.use_batch_norm = use_batch_norm
        if self.use_batch_norm:
            self.bn = nn.BatchNorm2d(num_features=output_ch, track_running_stats=False)
        self.use_nonlinearity = use_nonlinearity
        if self.use_nonlinearity:
            self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        if self.use_batch_norm:
            x = self.bn(x)
        if self.use_nonlinearity:
            x = self.relu(x)
        return x

class NetSimpleConv(nn.Module):
    def __init__(self, input_channels: int, 
                 target_dim: int,
                 hidden_size: int, 
                #  init_scale: float = 1.0,
                #  init_type='const_norm',
                 use_bias: bool = True,
                 use_batch_norm: bool = True):
        super(NetSimpleConv, self).__init__()

        self.hidden_size = hidden_size
        self.input_channels = input_channels
        self.target_dim = target_dim
        
        self.conv1_block = _ConvBlock(input_channels,hidden_size, kernel_size=3, stride=2, padding=1, use_bias=use_bias, use_batch_norm=use_batch_norm)
        self.conv2_block = _ConvBlock(hidden_size,hidden_size * 2, kernel_size=3, stride=2, padding=1, use_bias=use_bias, use_batch_norm=use_batch_norm)
        self.conv3_block = _ConvBlock(hidden_size * 2,hidden_size * 4, kernel_size=3, stride=2, padding=1, use_bias=use_bias, use_batch_norm=use_batch_norm)
        self.conv4_block = _ConvBlock(hidden_size * 4,hidden_size * 8, kernel_size=3, stride=2, padding=1, use_bias=use_bias, use_batch_norm=use_batch_norm)
        self.conv5_block = _ConvBlock(hidden_size * 8, target_dim, kernel_size=2, stride=1, padding=0, use_bias=use_bias, use_batch_norm=False, use_nonlinearity=False)

    def forward(self, x):

        x = self.conv1_block(x)
        x = self.conv2_block(x)
        x = self.conv3_block(x)
        x = self.conv4_block(x)
        x = self.conv5_block(x)

        x = x.flatten(start_dim=1)

        return x

def init_weights(m: nn.Module, init_scale: float = 1.0, const_norm: bool = True):

    if isinstance(m, nn.Conv2d):
        if const_norm:
            nn.init.normal_(m.weight, std=0.05)
            m.weight.data = init_scale * m.weight.data / torch.norm(m.weight.data,2)
        else:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.zero_()

    elif isinstance(m, nn.Linear):
        if const_norm:
            nn.init.normal_(m.weight, std=0.05)
            m.weight.data = init_scale * m.weight.data / torch.norm(m.weight.data,2)
        else:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            m.bias.data.zero_()
