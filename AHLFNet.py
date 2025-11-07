import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------ Cosine similarity with 8-neighborhood ------------------
def cosine_sim_8n(X, dilation=1):
    B,C,H,W = X.shape
    pad = dilation
    neighbors = []
    for dy in [-dilation,0,dilation]:
        for dx in [-dilation,0,dilation]:
            if dy==0 and dx==0:
                continue
            shifted = F.pad(X,(pad,pad,pad,pad))[:,:,pad+dy:pad+dy+H,pad+dx:pad+dx+W]
            neighbors.append(shifted)
    neighbors = torch.stack(neighbors,0)  # [8,B,C,H,W]
    X_center = X.unsqueeze(0)
    sim = F.cosine_similarity(X_center, neighbors, dim=2)
    sim = sim.mean(0,keepdim=True)
    sim = sim.permute(1,0,2,3)  # [B,1,H,W]
    return sim

# ------------------ Gate-Controlled Selector ------------------
class GCS(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,Z_l):
        as_w = cosine_sim_8n(Z_l,1)
        am_w = cosine_sim_8n(Z_l,2)
        al_w = cosine_sim_8n(Z_l,3)
        return as_w, am_w, al_w  # [B,1,2H,2W] each

# ------------------ Adaptive Low-Frequency Multi-Kernel Smoothing Unit ------------------
class ALFU(nn.Module):
    def __init__(self,C,up_factor=2):
        super().__init__()
        self.C = C
        self.up_factor = up_factor
        # 三条路径，每条路径 4 个卷积
        self.conv3 = nn.Sequential(*[nn.Conv2d(C,C,3,padding=1),nn.ReLU()]*4)
        self.conv5 = nn.Sequential(*[nn.Conv2d(C,C,5,padding=2),nn.ReLU()]*4)
        self.conv7 = nn.Sequential(*[nn.Conv2d(C,C,7,padding=3),nn.ReLU()]*4)

    def forward(self,Z_l,F_l_plus1,as_w,am_w,al_w):
        def up_path(conv,X):
            outs = [conv(X) for _ in range(4)]
            out_cat = torch.cat(outs,dim=1)  # [B,4C,H,W]
            out = F.pixel_shuffle(out_cat,2)  # [B,C,2H,2W]
            return out

        out3 = up_path(self.conv3,F_l_plus1) * as_w
        out5 = up_path(self.conv5,F_l_plus1) * am_w
        out7 = up_path(self.conv7,F_l_plus1) * al_w

        low_freq = out3 + out5 + out7
        return low_freq

# ------------------ Adaptive High-Frequency Edge Enhancement Unit ------------------
class AHFU(nn.Module):
    def __init__(self,C):
        super().__init__()
        self.C = C
        self.conv = nn.Conv2d(C,C*9,3,padding=1)

    def forward(self,Z_l):
        B,C,H,W = Z_l.shape
        U = self.conv(Z_l)
        U = U.view(B,C,9,H,W)
        W_lp = F.softmax(U,dim=2)
        E = torch.zeros_like(W_lp)
        E[:,:,4,:,:] = 1.0
        W_hp = E - W_lp

        Z_unfold = F.unfold(Z_l,kernel_size=3,padding=1)
        Z_unfold = Z_unfold.view(B,C,9,H,W)
        out = torch.einsum('b c k h w, b c k h w -> b c h w',Z_unfold,W_hp)+Z_l
        return out

# ------------------ Full AHLFNet ------------------
class AHLFNet(nn.Module):
    def __init__(self,hr_channels=128,lr_channels=128):
        super().__init__()
        self.proj_hr = nn.Conv2d(hr_channels, lr_channels,1)
        self.proj_lr = nn.Conv2d(lr_channels, lr_channels,1)
        self.gcs = GCS()
        self.alfu = ALFU(lr_channels)
        self.ahfu = AHFU(hr_channels)

    def forward(self,C_l,F_l_plus1):
        # ------------------ Preliminary fusion ------------------
        # F_l = C_l + UpS(F_l+1)
        F_up = F.interpolate(F_l_plus1, scale_factor=2, mode='bilinear', align_corners=False)
        F_l = C_l + F_up
        # Z_l = UpS(Proj(F_l+1)) + Proj(C_l)
        Z_l = F.interpolate(self.proj_lr(F_l_plus1), scale_factor=2, mode='bilinear', align_corners=False) + self.proj_lr(C_l)

        # ------------------ Gate-controlled weights ------------------
        as_w, am_w, al_w = self.gcs(Z_l)

        # ------------------ Low-frequency fusion ------------------
        low_freq = self.alfu(Z_l,F_l_plus1,as_w,am_w,al_w)

        # ------------------ High-frequency enhancement ------------------
        high_freq = self.ahfu(Z_l)

        return low_freq, high_freq, as_w, am_w, al_w, Z_l, F_l

# ------------------ Test ------------------
if __name__ == '__main__':
    B,C,H,W = 1,128,64,64
    C_l = torch.rand(B,C,2*H,2*W)
    F_l_plus1 = torch.rand(B,C,H,W)

    model = AHLFNet(hr_channels=C, lr_channels=C)
    low_freq, high_freq, as_w, am_w, al_w, Z_l, F_l = model(C_l,F_l_plus1)

    print("low_freq:",low_freq.shape)
    print("high_freq:",high_freq.shape)
    print("as_w:",as_w.shape)
    print("am_w:",am_w.shape)
    print("al_w:",al_w.shape)
    print("Z_l:",Z_l.shape)
    print("F_l:",F_l.shape)
