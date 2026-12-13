import torch
import torch.nn as nn
import torch.nn.functional as F
import math,os
import matplotlib.pyplot as plt
import numpy as np

from layers.CKBD import CheckerboardMaskedConv2d
from modules.utils import Demultiplexer, Multiplexer
from torch import Tensor

from compressai.ops import quantize_ste
from compressai.models import JointAutoregressiveHierarchicalPriors, Cheng2020Anchor
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers import conv3x3,subpel_conv3x3,ResidualBlock,GDN,ResidualBlockUpsample,ResidualBlockWithStride,MaskedConv2d
from compressai.models.utils import update_registered_buffers
from .arch_util import DCNv2Pack
from .Swin.swin_transformer_origin import SwinTransformerBlock_inpaint, SwinTransformerBlock_mod, SwinTransformerBlock_inpaint_mask
from einops import rearrange
import cv2 as cv

class g_s_align(nn.Module):
    def __init__(self,N):
        super().__init__()
        self.Res1 = nn.Sequential(nn.Conv2d(2*N,N,3,padding=1),ResidualBlock(N,N), ResidualBlockUpsample(N, N, 2),)
        self.Res2 = nn.Sequential(ResidualBlock(N,N),ResidualBlockUpsample(N, N, 2),)
        self.Res3 = nn.Sequential(ResidualBlock(N,N),ResidualBlockUpsample(N, N, 2),)
        self.head1 = ResidualBlock(N,N)
        self.head2 = ResidualBlock(N,N)
        self.head3 = ResidualBlock(N,N)

    def forward(self, x):

        x = self.Res1(x)
        x_1_out = self.head1(x)
        x = self.Res2(x)
        x_2_out = self.head2(x)
        x = self.Res3(x)
        x_3_out = self.head3(x)

        return x_3_out, x_2_out, x_1_out

    
class DCN_conv_thin(nn.Module):
    def __init__(self,in_chan, out_chan):
        super().__init__()
        self.DCN = DCNv2Pack(in_chan,out_chan,3,padding=1, deformable_groups=1)
        self.offset0 = nn.Sequential(nn.Conv2d(in_chan,out_chan,3,padding=1),nn.LeakyReLU(inplace=True))
    def forward(self, x, offset):
        offset = self.offset0(offset)
        x = self.DCN(x, offset)
        return x

class IF_fda(nn.Module):
    def __init__(self, in_channel, window_size, shift_size):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(in_channel, in_channel))
        self.transformer1 = SwinTransformerBlock_mod(dim=in_channel,num_heads=4,window_size=window_size,shift_size=0)
        self.transformer2 = SwinTransformerBlock_mod(dim=in_channel,num_heads=4,window_size=window_size,shift_size=shift_size)

    def forward(self, x):
        b,c,h,w = x.size()
        x_embedded = self.embedding(rearrange(x,"b c h w -> b (h w) c "))
        x_out1 = self.transformer1(x_embedded,h,w)
        x_out2 = self.transformer2(x_out1,h,w)
        x_out = rearrange(x_out2,"b (h w) c-> b c h w",h=h,w=w)
        
        return x_out


class IF(nn.Module):
    def __init__(self, in_channel, window_size, shift_size):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(in_channel, in_channel))
        self.transformer1 = SwinTransformerBlock_mod(dim=in_channel,num_heads=4,window_size=window_size,shift_size=shift_size)
        self.gate = nn.Sequential(ResidualBlock(in_channel,in_channel), nn.Conv2d(in_channel, 1, 3, padding=1), nn.Sigmoid())
        self.token = nn.Parameter(torch.randn(1, in_channel, 1, 1))

    def forward(self, x):
        b,c,h,w = x.size()
        mask = self.gate(x)
        x = x * mask + (1 - mask) * self.token
        x_embedded = self.embedding(rearrange(x,"b c h w -> b (h w) c"))
        x_out1 = self.transformer1(x_embedded,h,w)
        x_out = rearrange(x_out1,"b (h w) c-> b c h w",h=h,w=w)

        return x_out
    

class IF_out(nn.Module):
    def __init__(self, in_channel, window_size, shift_size):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(in_channel, in_channel))
        self.transformer1 = SwinTransformerBlock_mod(dim=in_channel,num_heads=4,window_size=window_size,shift_size=shift_size)

    def forward(self, x):
        b,c,h,w = x.size()
        x_embedded = self.embedding(rearrange(x,"b c h w -> b (h w) c"))
        x_out1 = self.transformer1(x_embedded,h,w)
        x_out = rearrange(x_out1,"b (h w) c-> b c h w",h=h,w=w)

        return x_out

class Highfreqguide_DSC(Cheng2020Anchor):
    def __init__(self, N=192, **kwargs):
        super().__init__(N=N, **kwargs)
        self.N = N
        self.chunk = 1
        self.g_a = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
            nn.Conv2d(N,N,3,stride=2,padding=1),
        )
        self.g_a_cor1 = nn.Sequential(
            ResidualBlockWithStride(3, N, stride=2),
            ResidualBlock(N, N),
        )
        self.g_a_cor2 = nn.Sequential(
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
        )
        self.g_a_cor3 = nn.Sequential(
            ResidualBlockWithStride(N, N, stride=2),
            ResidualBlock(N, N),
        )

        self.g_s = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
        )
        self.g_s2 = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
        )
        self.g_s3 = nn.Sequential(
            ResidualBlock(N, N),
            ResidualBlockUpsample(N, N, 2),
        )
        self.g_s4 = nn.Sequential(
            ResidualBlock(N, N),
            subpel_conv3x3(N, 3, 2),
        )
        self.g_s_align = g_s_align(N)
        self.DCNconv1 = DCN_conv_thin(N,N)
        self.DCNconv2 = DCN_conv_thin(N,N)
        self.DCNconv3 = DCN_conv_thin(N,N)
        
        self.entropy_parameters = nn.ModuleList(nn.Sequential(
            nn.Conv2d(2*N+int(2*N/self.chunk), N * 10 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(N * 10 // 3, N * 8 // 3, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(N * 8 // 3, int(2*N/(self.chunk)), 1),
        ) for i in range(self.chunk))

        
        self.context_prediction = nn.ModuleList(CheckerboardMaskedConv2d(
            int(N/self.chunk), int(2*N/self.chunk), kernel_size=5, padding=2, stride=1
        ) for i in range(self.chunk))

        self.cor_head1 = ResidualBlock(N,N)
        self.cor_head2 = ResidualBlock(N,N)
        self.cor_head3 = ResidualBlock(N,N)

        self.fda3_trans = IF_fda(N, 16, 8)
        self.inpaint = IF(N, 8, 0)
        self.inpaint1 = IF(N, 8, 4)
        self.inpaint2 = IF_out(N, 8, 0)

        self.flow3 = ResidualBlock(2*N,N)

    def forward(self, x, cor_x):

        y = self.g_a(x)
        
        z = self.h_a(y)
       

        z_hat, z_low_likelihoods = self.entropy_bottleneck(z)
    
        hyper_params = self.h_s(z_hat)

        num_channel = self.N / self.chunk
        slice_list = []
        for i in range(self.chunk):
            slice_list.append(int(num_channel))
        
        y_slices = y.split(tuple(slice_list), 1)
        y_hat_slices = []
        y_likelihood = []
        for slice_index, y_slice in enumerate(y_slices):

            sc_params = torch.zeros_like(hyper_params)
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((hyper_params, sc_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)

            y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

            y_half = y_hat_slice.clone()
            y_half[:, :, 0::2, 0::2] = 0
            y_half[:, :, 1::2, 1::2] = 0

            sc_params = self.context_prediction[slice_index](y_half)
            sc_params[:, :, 0::2, 1::2] = 0
            sc_params[:, :, 1::2, 0::2] = 0
            
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((hyper_params, sc_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat
            y_hat_slices.append(y_hat_slice)
            _, y_slice_likelihood = self.gaussian_conditional(y_slice, scales_hat, means=means_hat)
            y_likelihood.append(y_slice_likelihood)
    
        y_hat_slices = torch.cat((y_hat_slices), dim=1)
        y_likelihoods = torch.cat(y_likelihood, dim=1)

        y_cor_comp4 = self.g_a(cor_x.detach())
        y_flow = torch.cat((y_hat_slices,y_cor_comp4),dim=1)
        x_flow3, x_flow2, x_flow1 = self.g_s_align(y_flow)


        y_cor_1 = self.g_a_cor1(cor_x)
        y_cor_1_head = self.cor_head1(y_cor_1)

        y_cor_2 = self.g_a_cor2(y_cor_1)
        y_cor_2_head = self.cor_head2(y_cor_2)

        y_cor_3 = self.g_a_cor3(y_cor_2)
        y_cor_3_head = self.cor_head3(y_cor_3)


        ## stage 1:
        y_hat1 = self.g_s(y_hat_slices)
        y_cor_coarse1 = self.DCNconv1(y_cor_3_head,x_flow1)
        y_hat1_cat = y_hat1+y_cor_coarse1

        ## stage 2:
        y_hat2 = self.g_s2(y_hat1_cat)
        y_cor_coarse2 = self.DCNconv2(y_cor_2_head,x_flow2)
        y_hat2_cat = y_hat2+y_cor_coarse2

        ## stage 3:
        y_hat3 = self.g_s3(y_hat2_cat)
        y_cor_coarse3 = self.DCNconv3(y_cor_1_head,self.flow3(torch.cat((x_flow3,self.fda3_trans(y_hat3)),dim=1)))
        
        y_cor_coarse3_inpaint = self.inpaint(y_cor_coarse3)

        y_cor_coarse3_inpaint1 = self.inpaint1(y_cor_coarse3_inpaint)

        y_cor_coarse3_inpaint2 = self.inpaint2(y_cor_coarse3_inpaint1)

        y_out3 = y_hat3+y_cor_coarse3_inpaint2

        x_hat = self.g_s4(y_out3)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y_low":y_likelihoods,"z_low":z_low_likelihoods}# if self.mode == 1 else {"y_low":y_likelihoods,"z_low":z_low_likelihoods}
        }

    def compress(self, x):
        
        y = self.g_a(x)
        
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        params = self.h_s(z_hat)

        slice_list = []
        num_channel = self.N / self.chunk
        slice_list = []
        for i in range(self.chunk):
            slice_list.append(int(num_channel))
        y_slices = y.split(tuple(slice_list), 1)
        y_hat_slices = []
        symbols_list = []
        indexes_list = []
        y_strings = []
        # Notion: in compressai, the means must be subtracted before quantification.
        # In order to get y_half, we need subtract y_anchor's means and then quantize,
        # to get y_anchor's means, we have to go through 'gep' here
        for slice_index, y_slice in enumerate(y_slices):
            y_slice_anchor, y_slice_non_anchor = Demultiplexer(y_slice)
            sc_params = torch.zeros(y_slice.shape[0], y_slice.shape[1]*2, y_slice.shape[2], y_slice.shape[3]).cuda()
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((params,sc_params), dim=1))
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            scales_hat_anchor, _ = Demultiplexer(scales_hat)
            means_hat_anchor, _ = Demultiplexer(means_hat)
            index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)

            y_q_slice_anchor = self.gaussian_conditional.quantize(y_slice_anchor,
                                                                "symbols",means=means_hat_anchor)
            y_hat_slice_anchor = y_q_slice_anchor + means_hat_anchor
            
            symbols_list.extend(y_q_slice_anchor.reshape(-1).tolist())
            indexes_list.extend(index_anchor.reshape(-1).tolist())

            y_hat_slice = Multiplexer(y_hat_slice_anchor, torch.zeros_like(y_hat_slice_anchor))
            sc_params = self.context_prediction[slice_index](y_hat_slice)
            sc_params[:, :, 0::2, 1::2] = 0
            sc_params[:, :, 1::2, 0::2] = 0
            
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((params, sc_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)

            _, scales_hat_non_anchor = Demultiplexer(scales_hat)
            _, means_hat_non_anchor = Demultiplexer(means_hat)
            index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
            
            y_q_slice_non_anchor = self.gaussian_conditional.quantize(y_slice_non_anchor, "symbols", means_hat_non_anchor)
            y_hat_slice_non_anchor = y_q_slice_non_anchor + means_hat_non_anchor

            symbols_list.extend(y_q_slice_non_anchor.reshape(-1).tolist())
            indexes_list.extend(index_non_anchor.reshape(-1).tolist())

            y_hat_slice = Multiplexer(y_hat_slice_anchor, y_hat_slice_non_anchor)
            y_hat_slices.append(y_hat_slice)
            
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        encoder = BufferedRansEncoder()
        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)

        y_string = encoder.flush()
        y_strings.append(y_string)

        return {
            "strings": [y_strings, z_strings],
            "shape": z.size()[-2:],
        }
    
    def decompress(self, strings, shape, cor_x):
        
        y_cor_comp4 = self.g_a(cor_x.detach())

        
        num_channel = self.N / self.chunk
        slice_list = []
        for i in range(self.chunk):
            slice_list.append(int(num_channel))
        slice_list = [48,48,48,48]
        
        assert isinstance(strings, list) and len(strings) == 2
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)

        params = self.h_s(z_hat)

        slice_list = []
        num_channel = self.N / self.chunk
        slice_list = []
        for i in range(self.chunk):
            slice_list.append(int(num_channel))

        y_string = strings[0][0]

        y_hat_slices = []
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        decoder = RansDecoder()
        decoder.set_stream(y_string)
        for slice_index in range(len(slice_list)):

            zero_sc_params = torch.zeros(z_hat.shape[0], slice_list[slice_index]*2, z_hat.shape[2]*4, z_hat.shape[3]*4).to(z_hat.device)
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((params, zero_sc_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)

            scales_hat_anchor, _ = Demultiplexer(scales_hat)
            means_hat_anchor, _ = Demultiplexer(means_hat)
            index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)
            rv = decoder.decode_stream(index_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
            rv = torch.Tensor(rv).reshape(1, -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
            y_hat_slice_anchor = self.gaussian_conditional.dequantize(rv, means_hat_anchor)

            y_hat_slice = Multiplexer(y_hat_slice_anchor, torch.zeros_like(y_hat_slice_anchor))
            sc_params = self.context_prediction[slice_index](y_hat_slice)
            sc_params[:, :, 0::2, 1::2] = 0
            sc_params[:, :, 1::2, 0::2] = 0
            
            gaussian_params = self.entropy_parameters[slice_index](
                torch.cat((params, sc_params), dim=1)
            )
            scales_hat, means_hat = gaussian_params.chunk(2, 1)
            
            _, scales_hat_non_anchor = Demultiplexer(scales_hat)
            _, means_hat_non_anchor = Demultiplexer(means_hat)
            index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
            rv = decoder.decode_stream(index_non_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
            rv = torch.Tensor(rv).reshape(1, -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
            y_hat_slice_non_anchor = self.gaussian_conditional.dequantize(rv, means_hat_non_anchor)
            
            y_hat_slice = Multiplexer(y_hat_slice_anchor, y_hat_slice_non_anchor)
            y_hat_slices.append(y_hat_slice)

        y_hat_slices = torch.cat((y_hat_slices), dim=1)


        y_flow = torch.cat((y_hat_slices,y_cor_comp4),dim=1)
        x_flow3, x_flow2, x_flow1 = self.g_s_align(y_flow)


        y_cor_1 = self.g_a_cor1(cor_x)
        y_cor_1_head = self.cor_head1(y_cor_1)

        y_cor_2 = self.g_a_cor2(y_cor_1)
        y_cor_2_head = self.cor_head2(y_cor_2)

        y_cor_3 = self.g_a_cor3(y_cor_2)
        y_cor_3_head = self.cor_head3(y_cor_3)

        ## stage 1:
        y_hat1 = self.g_s(y_hat_slices)
        y_cor_coarse1 = self.DCNconv1(y_cor_3_head,x_flow1)
        y_hat1_cat = y_hat1+y_cor_coarse1

        ## stage 2:
        y_hat2 = self.g_s2(y_hat1_cat)
        y_cor_coarse2 = self.DCNconv2(y_cor_2_head,x_flow2)
        y_hat2_cat = y_hat2+y_cor_coarse2

        ## stage 3:
        y_hat3 = self.g_s3(y_hat2_cat)
        y_cor_coarse3 = self.DCNconv3(y_cor_1_head,self.flow3(torch.cat((x_flow3,self.fda3_trans(y_hat3)),dim=1)))
        y_cor_coarse3_inpaint = self.inpaint(y_cor_coarse3)
        y_cor_coarse3_inpaint1 = self.inpaint1(y_cor_coarse3_inpaint)
        y_cor_coarse3_inpaint2 = self.inpaint2(y_cor_coarse3_inpaint1)
        y_out3 = y_hat3+y_cor_coarse3_inpaint2

        x_hat = self.g_s4(y_out3).clamp_(0,1)
        
        return {
            "x_hat": x_hat,
        }