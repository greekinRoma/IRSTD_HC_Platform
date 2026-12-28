from torch import nn
import torch
from .TGDM import TGDM
from .SDecNet.segmentation import SGBDNet
class STGBDNet(nn.Module):
    def __init__(self,mid_channel=32,num_frame=5):
        super().__init__()


        if num_frame != 5:
            raise ValueError("The archived temporal basis requires exactly five frames")
        self.num_frame = num_frame
        self.single_model = SGBDNet(n_channels=1,n_classes=mid_channel)
        self.multi_model = TGDM(mid_channels=mid_channel,num_class=1,num_frames=num_frame)
        self.inp_conv = nn.Sequential(nn.Conv2d(in_channels=mid_channel,out_channels=mid_channel,kernel_size=3,padding=1))
        self.bn = nn.BatchNorm3d(num_features=num_frame)
    def forward(self,inp):
        if inp.ndim != 5 or inp.shape[1:3] != (1, self.num_frame):
            raise ValueError("Expected input [B, 1, 5, H, W], oldest frame first")
        if min(inp.shape[-2:]) < 32 or any(d % 16 for d in inp.shape[-2:]):
            raise ValueError("H and W must be at least 32 and divisible by 16")
        features = []
        for i in range(self.num_frame):
            features.append(self.single_model(inp[:,:,i]))
        features = torch.stack(features,dim=1)
        features = self.bn(features)
        out = self.multi_model(features)
        out = out[:,None,:,:,:]
        return out
