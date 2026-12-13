
import torch
import torchvision
from distutils.version import LooseVersion
from torch import nn as nn
from torch.nn import init as init
from .dcn import ModulatedDeformConvPack, modulated_deform_conv
from einops import rearrange
import torch.nn.init as init
# lxh add 1.7
class MaskCNN(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super(MaskCNN, self).__init__(*args, **kwargs)
        self.register_buffer('mask', self.weight.data.clone())
        _, _, kH, kW = self.weight.size()
        self.mask.fill_(1)
        self.mask[:, :, kH // 2, kW // 2] = 0

    def forward(self, x):
        self.weight.data *= self.mask
        return super(MaskCNN, self).forward(x)
# lxh add 1.7 end
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # GRU层
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        
        # 输出层
        self.fc = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        # GRU过程
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.gru(x, h0)
        
        # 输出层
        out = self.fc(out)
        return out
class DCNv2Pack(ModulatedDeformConvPack):
    """Modulated deformable conv for deformable alignment.

    Different from the official DCNv2Pack, which generates offsets and masks
    from the preceding features, this DCNv2Pack takes another different
    features to generate offsets and masks.

    ``Paper: Delving Deep into Deformable Alignment in Video Super-Resolution``
    """

    def forward(self, x, feat):
        out = self.conv_offset(feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        # if offset_in != None:
        #     o1_plus,o2_plus = torch.chunk(offset_in,2,dim=-1)
        #     offset = torch.cat((o1_plus.unsqueeze(2).unsqueeze(2), o2_plus.unsqueeze(2).unsqueeze(2)), dim=1)
        #     print("here")
        # else:
        offset = torch.cat((o1, o2), dim=1)
        # offset_horizon = torch.cat((o2, o1),dim=1)
        # offset_out = offset.clone()
        mask = torch.sigmoid(mask)
        # if offset_in != None:
        #     offset_abs = torch.mean(torch.abs(o1_plus))
        #     if offset_abs < 0.5:
        #         print(f'Offset abs mean is {offset_abs}, smaller than 0.5.')
        # offset_absmean = torch.mean(torch.abs(offset))
        # if offset_absmean > 50:
        #     # logger = get_root_logger()
        #     # logger.warning(f'Offset abs mean is {offset_absmean}, larger than 50.')
        #     print(f'Offset abs mean is {offset_absmean}, larger than 50.')

        if LooseVersion(torchvision.__version__) >= LooseVersion('0.9.0'):
            return torchvision.ops.deform_conv2d(x, offset, self.weight, self.bias, self.stride, self.padding,
                                                 self.dilation, mask)
        else:
            return modulated_deform_conv(x, offset, mask, self.weight, self.bias, self.stride, self.padding,
                                         self.dilation, self.groups, self.deformable_groups)

class DCNv2Pack_lstm(ModulatedDeformConvPack):
    """Modulated deformable conv for deformable alignment.

    Different from the official DCNv2Pack, which generates offsets and masks
    from the preceding features, this DCNv2Pack takes another different
    features to generate offsets and masks.

    ``Paper: Delving Deep into Deformable Alignment in Video Super-Resolution``
    """
    def __init__(self, *args, **kwargs):
        super(DCNv2Pack_lstm, self).__init__(*args, **kwargs)

        self.gru1 = LSTMModel(9,9,1)
        self.gru2 = LSTMModel(9,9,1)
    def forward(self, x, feat):
        out = self.conv_offset(feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        # if offset_in != None:
        #     o1_plus,o2_plus = torch.chunk(offset_in,2,dim=-1)
        #     offset = torch.cat((o1_plus.unsqueeze(2).unsqueeze(2), o2_plus.unsqueeze(2).unsqueeze(2)), dim=1)
        #     print("here")
        # else:
        offset = torch.cat((o1, o2), dim=1)
        offset_clone = offset.clone()
        offset_x = offset_clone[:,::2,:,:]
        offset_y = offset_clone[:,1::2,:,:]
        b,c,h,w = offset_clone.size()
        offset_x_lstm = rearrange(self.gru1(rearrange(offset_x,"b c h w -> b (h w) c")),"b (h w) c -> b c h w",h=h,w=w)
        offset_y_lstm = rearrange(self.gru2(rearrange(offset_y,"b c h w -> b (h w) c")),"b (h w) c -> b c h w",h=h,w=w)
        offset_clone[:,::2,:,:] = offset_clone[:,::2,:,:] + offset_x_lstm
        offset_clone[:,1::2,:,:] = offset_clone[:,1::2,:,:] + offset_y_lstm

        # offset_horizon = torch.cat((o2, o1),dim=1)
        # offset_out = offset.clone()
        mask = torch.sigmoid(mask)
        # if offset_in != None:
        #     offset_abs = torch.mean(torch.abs(o1_plus))
        #     if offset_abs < 0.5:
        #         print(f'Offset abs mean is {offset_abs}, smaller than 0.5.')
        # offset_absmean = torch.mean(torch.abs(offset))
        # if offset_absmean > 50:
        #     # logger = get_root_logger()
        #     # logger.warning(f'Offset abs mean is {offset_absmean}, larger than 50.')
        #     print(f'Offset abs mean is {offset_absmean}, larger than 50.')

        if LooseVersion(torchvision.__version__) >= LooseVersion('0.9.0'):
            return torchvision.ops.deform_conv2d(x, offset, self.weight, self.bias, self.stride, self.padding,
                                                 self.dilation, mask)
        else:
            return modulated_deform_conv(x, offset, mask, self.weight, self.bias, self.stride, self.padding,
                                         self.dilation, self.groups, self.deformable_groups)

class DCNv2PackDepth(ModulatedDeformConvPack):
    """Modulated deformable conv for deformable alignment.

    Different from the official DCNv2Pack, which generates offsets and masks
    from the preceding features, this DCNv2Pack takes another different
    features to generate offsets and masks.

    ``Paper: Delving Deep into Deformable Alignment in Video Super-Resolution``
    """
    def __init__(self, *args, **kwargs):
        super(DCNv2PackDepth, self).__init__(*args, **kwargs)
        self.mask_depth = nn.Conv2d(self.in_channels,
            1,
            kernel_size=self.kernel_size,
            stride=1,
            padding=1,
            groups=self.groups,
            bias=True)
        # self.coef_x = nn.Parameter(torch.randn(1))
        # self.coef_y = nn.Parameter(torch.randn(1))
        self.depth_k = nn.Conv2d(self.in_channels,1,3,padding=1)
        self.depth_b = nn.Conv2d(self.in_channels,1,3,padding=1)
        self.depth_c = nn.Conv2d(self.in_channels,1,3,padding=1)

    def forward(self, x, feat, depth_map, offset):
        out = self.conv_offset(feat)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        mask_depth = self.mask_depth(feat)
        # if offset_in != None:
        #     o1_plus,o2_plus = torch.chunk(offset_in,2,dim=-1)
        #     offset = torch.cat((o1_plus.unsqueeze(2).unsqueeze(2), o2_plus.unsqueeze(2).unsqueeze(2)), dim=1)
        #     print("here")
        # else:
        # depth_map_x, depth_map_y = torch.chunk(depth_map,2,dim=1)
        # offset = torch.cat((o1,o2),dim=1)
        # if offset == None:
        #     offset = torch.cat((o1,o2),dim=1)
        # else:
        #     offset = offset
        offset_clone = offset.detach()
        offset_clone_clone = offset_clone.clone()
        offset_x = offset_clone[:,::2,:,:]
        offset_y = offset_clone[:,1::2,:,:]

        # offset_horizon = torch.cat((o2, o1),dim=1)
        mask = torch.sigmoid(mask)
        mask_depth = torch.sigmoid(mask_depth)
        rounded_mask = torch.round(mask_depth)-mask_depth.detach() + mask_depth

        b, c, h, w = mask_depth.size()
        mask_depth_re = rearrange(mask_depth,'b c h w -> b c (h w)')
        mask_depth_re_soft = torch.softmax(mask_depth_re,dim=-1)
        mask_depth_fn = rearrange(mask_depth_re_soft,'b c (h w) -> b c h w',h=h,w=w)

        # depth_map_kx, depth_map_ky = torch.chunk(self.depth_k(depth_map),2,dim=1)
        # depth_map_bx, depth_map_by = torch.chunk(self.depth_b(depth_map),2,dim=1)
        
        # depth_map_cx, depth_map_cy = torch.chunk(self.depth_c(depth_map),2,dim=1)
        depth_map_k = self.depth_k(depth_map)
        depth_map_b = self.depth_b(depth_map)
        depth_map_c = self.depth_c(depth_map)
        coef_x = offset_x * depth_map_k + depth_map_b
        coef_y = offset_y * depth_map_k + depth_map_b

        coef_x = torch.sum((coef_x*mask_depth_fn),dim=(2,3))
        coef_y = torch.sum((coef_y*mask_depth_fn),dim=(2,3))

        
        # coef_x = torch.sum((coef_x * rounded_mask),dim=(2,3)) / (torch.sum(rounded_mask,dim=(2,3))+1e-9)
        # coef_y = torch.sum((coef_y * rounded_mask),dim=(2,3)) / (torch.sum(rounded_mask,dim=(2,3))+1e-9)

        # coef_y = torch.mean((coef_y),dim=(2,3))  # 解决一下
        # coef_x = torch.mean((coef_x),dim=(2,3))

        # print(coef_x.size())
        # print(depth_map_x.size())

        # print(offset[:,::2,:,:].size())
        offset_clone_clone[:,::2,:,:] = (coef_x.unsqueeze(2).unsqueeze(3) / (depth_map_c+1e-9))
        offset_clone_clone[:,1::2,:,:] = (coef_y.unsqueeze(2).unsqueeze(3) / (depth_map_c+1e-9))

        # offset[:,::2,:,:] = (coef_x.unsqueeze(2).unsqueeze(3) / (depth_map_x+1e-9))
        # offset[:,1::2,:,:] = (coef_y.unsqueeze(2).unsqueeze(3) / (depth_map_y+1e-9))
        # if offset_in != None:
        #     offset_abs = torch.mean(torch.abs(o1_plus))
        #     if offset_abs < 0.5:
        #         print(f'Offset abs mean is {offset_abs}, smaller than 0.5.')
        # offset_absmean = torch.mean(torch.abs(offset))
        # if offset_absmean > 50:
        #     # logger = get_root_logger()
        #     # logger.warning(f'Offset abs mean is {offset_absmean}, larger than 50.')
        #     print(f'Offset abs mean is {offset_absmean}, larger than 50.')

        if LooseVersion(torchvision.__version__) >= LooseVersion('0.9.0'):
            return offset_clone_clone,torchvision.ops.deform_conv2d(x, offset_clone_clone, self.weight, self.bias, self.stride, self.padding,
                                                 self.dilation, mask)
        else:
            return modulated_deform_conv(x, offset, mask, self.weight, self.bias, self.stride, self.padding,
                                         self.dilation, self.groups, self.deformable_groups)
        
class DCNv2pre(ModulatedDeformConvPack):
    """Modulated deformable conv for deformable alignment.

    Different from the official DCNv2Pack, which generates offsets and masks
    from the preceding features, this DCNv2Pack takes another different
    features to generate offsets and masks.

    ``Paper: Delving Deep into Deformable Alignment in Video Super-Resolution``
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pre_conv = MaskCNN(self.in_channels,
            self.deformable_groups * 3 * self.kernel_size[0] * self.kernel_size[1],
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=True)

    def forward(self, x, feat, offset_in=None):
        out = self.conv_offset(feat)
        out_pre = self.pre_conv(feat)

        o1, o2, mask = torch.chunk(out, 3, dim=1)
        o1_pre, o2_pre, mask_pre = torch.chunk(out, 3, dim=1)
        offset_pre = torch.cat((o1_pre, o2_pre), dim=1)
        offset = torch.cat((o1, o2), dim=1)
        offset = offset_pre + offset
        mask = torch.sigmoid(mask+mask_pre)

        # offset_absmean = torch.mean(torch.abs(offset))
        # if offset_absmean > 50:
        #     # logger = get_root_logger()
        #     # logger.warning(f'Offset abs mean is {offset_absmean}, larger than 50.')
        #     print(f'Offset abs mean is {offset_absmean}, larger than 50.')

        if LooseVersion(torchvision.__version__) >= LooseVersion('0.9.0'):
            return torchvision.ops.deform_conv2d(x, offset, self.weight, self.bias, self.stride, self.padding,
                                                 self.dilation, mask)
        else:
            return modulated_deform_conv(x, offset, mask, self.weight, self.bias, self.stride, self.padding,
                                         self.dilation, self.groups, self.deformable_groups)

