import torch
import torch.nn as nn
from .KANLayer import KANLayer

class MultKAN(nn.Module):
    def __init__(self, width=None, grid=3, k=3, noise_scale=0.1, 
                 scale_base_mu=0.0, scale_base_sigma=1.0, 
                 base_fun=torch.nn.SiLU(), 
                 grid_eps=0.02, grid_range=[-1, 1], 
                 sp_trainable=True, sb_trainable=True, sparse_init=False, 
                 seed=1, device='cpu'):
        super(MultKAN, self).__init__()
        
        # Thiết lập Random Seed
        torch.manual_seed(seed)
        import numpy as np
        np.random.seed(seed)
        
        self.depth = len(width) - 1
        self.width = width
        self.act_fun = nn.ModuleList()
        
        for l in range(self.depth):
            in_dim = width[l]
            out_dim = width[l+1]
            layer = KANLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                num=grid,
                k=k,
                noise_scale=noise_scale,
                scale_base_mu=scale_base_mu,
                scale_base_sigma=scale_base_sigma,
                scale_sp=1.0,
                base_fun=base_fun,
                grid_eps=grid_eps,
                grid_range=grid_range,
                sp_trainable=sp_trainable,
                sb_trainable=sb_trainable,
                sparse_init=sparse_init,
                device=device
            )
            self.act_fun.append(layer)
            
        self.to(device)
        self.device = device
        
    def to(self, device):
        super(MultKAN, self).to(device)
        self.device = device
        for kanlayer in self.act_fun:
            kanlayer.to(device)
        return self
        
    def forward(self, x):
        # Truyền tuần tự qua các lóp KANLayer
        for l in range(self.depth):
            x, preacts, postacts, postspline = self.act_fun[l](x)
            
        return x

    def update_grid_from_samples(self, x):
        """
        Cập nhật grid dựa trên phân phối của mẫu đầu vào. 
        Mục đích: làm mịn grid ở những nơi có dữ liệu phân bổ dày đặc.
        """
        for l in range(self.depth):
            # Lưu lại x trước khi đẩy qua layer
            input_val = x.clone()
            x, _, _, _ = self.act_fun[l](x)
            self.act_fun[l].update_grid_from_samples(input_val)

KAN = MultKAN
