
from copy import deepcopy
import torch
import tqdm
import torch.nn as nn
from torch.optim.lr_scheduler import ExponentialLR
from utils import printProgressBar
from modules.partialconv2d import PartialConv2d as PConv2D
from modules.submodules import CRPSLoss, EarlyStopping, MSELoss, afCRPSLoss
from modules.tft_submodules import VariableSelectionNetwork, VariableSelectionNetwork_mod

class TransposePConv2DSeq(nn.Module):

    def __init__(self, N, L, H, W, D):
        super().__init__()

        self.up1 = nn.Upsample(scale_factor=(H//4, W//4), mode='nearest')
        self.pconv1 = PConv2D(D, D//2, kernel_size=(2, 2), stride=(1, 1), multi_channel=False, return_mask=False)
        self.up2 = nn.Upsample(size=(H//2, W//2), mode='nearest')
        self.pconv2 = PConv2D(D//2, D//4, kernel_size=(2, 2), stride=(1, 1), multi_channel=False, return_mask=False)
        self.up3 = nn.Upsample(size=(H, W), mode='nearest')
        self.pconv3 = PConv2D(D//4, N*L, kernel_size=(2, 2), stride=(1, 1), padding='same', multi_channel=False, return_mask=False)
        self.unflatten = nn.Unflatten(1, (L, N))

    def forward(self, x, xmasks):
        
        x = self.up1(x)
        x = self.pconv1((x, xmasks[-1]))
        x = nn.GELU()(x)
        x = self.up2(x)
        x = self.pconv2((x, xmasks[-2]))
        x = nn.GELU()(x)
        x = self.up3(x)
        x = self.pconv3((x, xmasks[-3]))
        x = self.unflatten(x)
        
        return x

class PConv2DSeq(nn.Module):

    def __init__(self, H, W, D):
        super().__init__()
        self.pconv1 = PConv2D(1, D//4, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True)
        self.pconv2 = PConv2D(D//4, D//2, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True)
        self.pconv3 = PConv2D(D//2, D, kernel_size=(H//4, W//4), stride=(H//4, W//4), multi_channel=False, return_mask=False)

    def forward(self, x, xmask):
        x, xmask1 = self.pconv1((x, xmask))
        x, xmask2 = self.pconv2((x, xmask1))
        x = self.pconv3((x, xmask2))
        xmasks = [xmask, xmask1, xmask2]
        return x, xmasks

class TelNet_MC_Categ(nn.Module):
    def __init__(self, N, H, W, I, D, T, L, drop, latent_dim=32, head=True):
        super(TelNet_MC_Categ, self).__init__()
        self.L = L
        self.latent_dim = latent_dim

        # Downscaling (encoder) - using PConv2D
        self.auto_emb = PConv2DSeq(H, W, D)

        # Upscaling (decoder) – using Upsample + PConv2d
        self.auto_up = TransposePConv2DSeq(N, L, H, W, D)

        self.cov_emb = nn.ModuleList([nn.Linear(1, D, False) for _ in range(I)])
        self.static_emb = nn.Linear(12, D, False)
        self.varsel = VariableSelectionNetwork({f'{i}':D for i in range(I+1)}, D, 
                                               input_embedding_flags={f'{i}':True for i in range(I+1)}, 
                                               dropout=0.)
        self.layer_norm1 = nn.LayerNorm(D)
        self.fc_encoder = nn.Sequential(
            nn.Linear(D, D//2),
            # nn.Linear(D//2, latent_dim)
        )
        self.fc_decoder = nn.Sequential(
            nn.Linear(latent_dim, D//2), 
            nn.Linear(D//2, D)
        )
        self.lstm_encoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.lstm_decoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.dropout = nn.Dropout(drop)
        self.layer_norm2 = nn.LayerNorm(D)
        self.layer_norm3 = nn.LayerNorm(D)
        self.layer_norm4 = nn.LayerNorm(D)
        self.layer_norm5 = nn.LayerNorm(D)
        self.fc_mu = nn.Linear(D//2, latent_dim)
        self.fc_logvar = nn.Linear(D//2, latent_dim)
        if head:
            self.head = nn.Sequential(
                nn.Linear(D, N*H*W),
                nn.Unflatten(-1, (N, H, W))
            )
        else:
            self.head = nn.Identity()
        self.probs = nn.Softmax(dim=2)
        # self.init_weights()

    def init_weights(self, scale=1.):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.trunc_normal_(param, std=scale)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            # elif isinstance(m, nn.Conv2d):
            #     nn.init.trunc_normal_(m.weight, std=scale)
            #     nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")
    
    def forward(self, X, xmask):
        Xauto, Xcov, Xstatic = X
        B, T, H, W = Xauto.shape  # B, T, H, W
        _, _, I = Xcov.shape  # B, T, I

        xmask = xmask[0:1, 0:1]
        Xstatic = torch.stack([torch.roll(Xstatic, i, 1) for i in range(-T+1, self.L+1)], 1)
        Xstatic = self.static_emb(Xstatic.view(B*(T+self.L), -1)).view(B, T+self.L, -1)
        Xstatic_lag = Xstatic[:, :T]  # B, T, D
        Xstatic_lead = Xstatic[:, T:]  # B, L, D
        Xstatic_lead = self.dropout(Xstatic_lead)
        Xstatic_lag = self.dropout(Xstatic_lag)
        # Xstatic_lead = self.lead_emb(Xstatic_lead.view(B*self.L, -1)).view(B, self.L, -1)  # B, L, D
        
        Xauto_emb = []
        for t in range(T):
            Xout, _ = self.auto_emb(Xauto[:, t:t+1], xmask)  # B, D, 1, 1
            Xauto_emb.append(Xout.squeeze((2, 3)))
        Xauto_emb = torch.stack(Xauto_emb, 1)  # B, T, D
        Xauto_emb = self.dropout(Xauto_emb)

        Xcov_emb = []
        for i in range(I):
            Xcov_emb_i = []
            for t in range(T):
                Xout = self.cov_emb[i](Xcov[:, t:t+1, i])
                Xcov_emb_i.append(Xout)
            Xcov_emb.append(torch.stack(Xcov_emb_i, 1))
        Xcov_emb = torch.stack(Xcov_emb, 2)  # B, T, I, D
        Xcov_emb = self.dropout(Xcov_emb)
        Xemb = torch.concat((Xauto_emb[:, :, None], Xcov_emb), 2)  # B, T, I+1, D

        Xsel = []
        for t in range(T):
            Xin = {f'{p}': Xemb[:, t, p] + Xstatic_lag[:, t] for p in range(Xemb.shape[2])}
            Xout, varsel_wgts = self.varsel(Xin)  # [B, D], [B, I+1]
            Xsel.append(Xout)
        Xemb = torch.stack(Xsel, 1)  # B, T, D
        Xemb = self.layer_norm1(Xemb)  # B, T, D

        yemb = []
        wgts = [varsel_wgts]
        for l in range(self.L):
            Xemb = self.dropout(Xemb)
            ydec, _ = self.lstm_decoder(Xemb)  # B, T, D  or B, 1, D
            ydec = self.layer_norm2(ydec[:, -1:])  # B, 1, D
            ydec = ydec[:, -1:] + Xstatic_lead[:, l:l+1]  # B, 1, D
            yemb.append(ydec.squeeze(1))  # B, 1, D
            if l < self.L-1:
                Xemb_ = torch.concat((ydec[:, :, None], Xcov_emb[:, -1:] + Xstatic_lag[:, -1:, None].repeat_interleave(I, 2)), 2)  # B, 1, I+1, D
                Xin = {f'{p}': Xemb_[:, 0, p] for p in range(Xemb_.shape[2])}
                Xout, varsel_wgts = self.varsel(Xin)  # [B, D], [B, I+1]
                Xout = self.layer_norm3(Xout)  # B, D
                wgts.append(varsel_wgts)
                Xemb = Xout.unsqueeze(1)
        yemb = torch.stack(yemb, 1)  # B, L, D
        wgts = torch.stack(wgts, 1).squeeze(2)  # B, L, I+1
        yemb = self.dropout(yemb)
        Y = self.head(yemb)  # B, L, N, H, W
        Y = self.probs(Y)
        
        return Y, wgts

class TelNet_KL_Categ(nn.Module):
    def __init__(self, N, H, W, I, D, T, L, drop, latent_dim=32, head=True):
        super(TelNet_KL_Categ, self).__init__()
        self.L = L
        self.latent_dim = latent_dim

        # Downscaling (encoder) - using PConv2D
        self.auto_emb = PConv2DSeq(H, W, D)

        # Upscaling (decoder) – using Upsample + PConv2d
        self.auto_up = TransposePConv2DSeq(N, L, H, W, D)

        self.cov_emb = nn.ModuleList([nn.Linear(1, D, False) for _ in range(I)])
        self.static_emb = nn.Linear(12, D, False)
        self.varsel = VariableSelectionNetwork({f'{i}':D for i in range(I+1)}, D, 
                                               input_embedding_flags={f'{i}':True for i in range(I+1)}, 
                                               dropout=0.)
        self.layer_norm1 = nn.LayerNorm(D)
        self.fc_encoder = nn.Sequential(
            nn.Linear(D, D//2),
            # nn.Linear(D//2, latent_dim)
        )
        self.fc_decoder = nn.Sequential(
            nn.Linear(latent_dim, D//2), 
            nn.Linear(D//2, D)
        )
        self.lstm_encoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.lstm_decoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.dropout = nn.Dropout(drop)
        self.layer_norm2 = nn.LayerNorm(D)
        self.layer_norm3 = nn.LayerNorm(D)
        self.layer_norm4 = nn.LayerNorm(D)
        self.layer_norm5 = nn.LayerNorm(D)
        self.fc_mu = nn.Linear(D//2, latent_dim)
        self.fc_logvar = nn.Linear(D//2, latent_dim)
        if head:
            self.head = nn.Sequential(
                nn.Linear(D, N*H*W),
                nn.Unflatten(-1, (N, H, W))
            )
        else:
            self.head = nn.Identity()
        self.probs = nn.Softmax(dim=2)
        self.init_weights()

    def init_weights(self, scale=1.):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.trunc_normal_(param, std=scale)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            # elif isinstance(m, nn.Conv2d):
            #     nn.init.trunc_normal_(m.weight, std=scale)
            #     nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample_isotropic_gaussian_noise(self, shape, alpha=0.5):
        noise = torch.randn(shape) * alpha
        return noise.to(next(self.parameters()).device)
    
    def forward(self, X, xmask, sample=True, perturb=False):
        Xauto, Xcov, Xstatic = X
        B, T, H, W = Xauto.shape
        _, _, I = Xcov.shape

        xmask = xmask[0:1, 0:1]
        Xstatic = torch.stack([torch.roll(Xstatic, i, 1) for i in range(-T+1, self.L+1)], 1)
        Xstatic = self.static_emb(Xstatic.view(B*(T+self.L), -1)).view(B, T+self.L, -1)
        Xstatic_lag = Xstatic[:, :T]
        Xstatic_lead = Xstatic[:, T:]
        Xstatic_lead = self.dropout(Xstatic_lead)
        Xstatic_lag = self.dropout(Xstatic_lag)

        Xauto_emb = []
        for t in range(T):
            Xout, _ = self.auto_emb(Xauto[:, t:t+1], xmask)
            Xauto_emb.append(Xout.squeeze((2, 3)))
        Xauto_emb = torch.stack(Xauto_emb, 1)
        Xauto_emb = self.dropout(Xauto_emb)  # B, T, I+1, D

        Xcov_emb = []
        for i in range(I):
            Xcov_emb_i = []
            for t in range(T):
                Xout = self.cov_emb[i](Xcov[:, t:t+1, i])
                Xcov_emb_i.append(Xout)
            Xcov_emb.append(torch.stack(Xcov_emb_i, 1))
        Xcov_emb = torch.stack(Xcov_emb, 2)
        Xcov_emb = self.dropout(Xcov_emb)
        Xemb = torch.concat((Xauto_emb[:, :, None], Xcov_emb), 2)  # B, T, I+1, D
        Xemb = self.layer_norm1(Xemb)  # B, T, I+1, D

        # First pass into the decoder
        Xsel = []
        for t in range(T):
            Xin = {f'{p}': Xemb[:, t, p] + Xstatic_lag[:, t] for p in range(Xemb.shape[2])}
            Xout, varsel_wgts = self.varsel(Xin)
            Xsel.append(Xout)
        Xemb = torch.stack(Xsel, 1)  # B, T, D
        Xemb = self.layer_norm2(Xemb)  # B, T, D
        Xemb = self.dropout(Xemb)
        Xemb, _ = self.lstm_decoder(Xemb)
        Xemb = self.layer_norm3(Xemb[:, -1])  # B, D
        
        Xemb = self.fc_encoder(Xemb)  # B, D//4
        # Variational latent space
        mu = self.fc_mu(Xemb)  # B, Dlatent
        logvar = self.fc_logvar(Xemb)  # B, Dlatent
        yemb = []
        for l in range(self.L):
            if sample:
                z = self.reparameterize(mu, logvar)  # B, Dlatent
            else:
                z = mu
            if perturb:
                z += self.sample_isotropic_gaussian_noise(z.shape, alpha=0.5)  # B, Dlatent
            z = self.dropout(z)
            ydec = self.fc_decoder(z)  # B, 
            ydec = self.layer_norm4(ydec)
            ydec = ydec + Xstatic_lead[:, l]  # B, D
            yemb.append(ydec)
        yemb = torch.stack(yemb, 1)  # B, L, D
        yemb = self.dropout(yemb)
        Y = self.head(yemb)
        Y = self.probs(Y)
        wgts = varsel_wgts.repeat_interleave(self.L, dim=1)
        return Y, wgts, mu, logvar

class TelNet_MC_ENS(nn.Module):

    def __init__(self, N, H, W, I, D, T, L, drop, head=True):
        super(TelNet_MC_ENS, self).__init__()
        self.L = L

        self.auto_emb = nn.Sequential(
            PConv2D(1, D//4, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True),
            PConv2D(D//4, D//2, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True),
            PConv2D(D//2, D, kernel_size=(H//4, W//4), stride=(H//4, W//4), multi_channel=False, return_mask=False)
        )
        self.cov_emb = nn.ModuleList([nn.Linear(1, D, False) for _ in range(I)])
        self.static_emb = nn.Linear(12, D, False)
        self.varsel = VariableSelectionNetwork({f'{i}':D for i in range(I+1)}, D, 
                                               input_embedding_flags={f'{i}':True for i in range(I+1)}, 
                                               dropout=0.)
        self.layer_norm1 = nn.LayerNorm(D)
        self.decoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.dropout = nn.Dropout(drop)
        self.layer_norm2 = nn.LayerNorm(D)
        self.layer_norm3 = nn.LayerNorm(D)
        # self.attn = InterpretableMultiHeadAttention(1, D, drop)
        if head:
            self.head = nn.Sequential(
                nn.Linear(D, N*H*W),
                nn.Unflatten(-1, (N, H, W))
            )
        else:
            self.head = nn.Identity()
       
        self.init_weights()
    
    def init_weights(self, scale=0.02):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=scale)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.trunc_normal_(param, std=scale)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=scale)
                nn.init.zeros_(m.bias)

    def forward(self, X, xmask):

        Xauto, Xcov, Xstatic = X
        B, T, H, W = Xauto.shape  # B, T, H, W
        _, _, I = Xcov.shape  # B, T, I

        xmask = xmask[0:1, 0:1]
        Xstatic = torch.stack([torch.roll(Xstatic, i, 1) for i in range(-T+1, self.L+1)], 1)
        Xstatic = self.static_emb(Xstatic.view(B*(T+self.L), -1)).view(B, T+self.L, -1)
        Xstatic_lag = Xstatic[:, :T]  # B, T, D
        Xstatic_lead = Xstatic[:, T:]  # B, L, D
        Xstatic_lead = self.dropout(Xstatic_lead)
        Xstatic_lag = self.dropout(Xstatic_lag)
        # Xstatic_lead = self.lead_emb(Xstatic_lead.view(B*self.L, -1)).view(B, self.L, -1)  # B, L, D
        
        Xauto_emb = []
        for t in range(T):
            Xin = (Xauto[:, t:t+1], xmask)
            Xout = self.auto_emb(Xin)  # B, D, 1, 1
            Xauto_emb.append(Xout.squeeze((2, 3)))
        Xauto_emb = torch.stack(Xauto_emb, 1)  # B, T, D
        Xauto_emb = self.dropout(Xauto_emb)

        Xcov_emb = []
        for i in range(I):
            Xcov_emb_i = []
            for t in range(T):
                Xout = self.cov_emb[i](Xcov[:, t:t+1, i])
                Xcov_emb_i.append(Xout)
            Xcov_emb.append(torch.stack(Xcov_emb_i, 1))
        Xcov_emb = torch.stack(Xcov_emb, 2)  # B, T, I, D
        Xcov_emb = self.dropout(Xcov_emb)
        Xemb = torch.concat((Xauto_emb[:, :, None], Xcov_emb), 2)  # B, T, I+1, D

        Xsel = []
        for t in range(T):
            Xin = {f'{p}': Xemb[:, t, p] + Xstatic_lag[:, t] for p in range(Xemb.shape[2])}
            Xout, varsel_wgts = self.varsel(Xin)  # [B, D], [B, I+1]
            Xsel.append(Xout)
        Xemb = torch.stack(Xsel, 1)  # B, T, D
        Xemb = self.layer_norm1(Xemb)  # B, T, D

        yemb = []
        wgts = [varsel_wgts]
        for l in range(self.L):
            Xemb = self.dropout(Xemb)
            ydec, _ = self.decoder(Xemb)  # B, T, D  or B, 1, D
            ydec = self.layer_norm2(ydec[:, -1:])  # B, 1, D
            ydec = ydec[:, -1:] + Xstatic_lead[:, l:l+1]  # B, 1, D
            yemb.append(ydec.squeeze(1))  # B, 1, D
            if l < self.L-1:
                Xemb_ = torch.concat((ydec[:, :, None], Xcov_emb[:, -1:] + Xstatic_lag[:, -1:, None].repeat_interleave(I, 2)), 2)  # B, 1, I+1, D
                Xin = {f'{p}': Xemb_[:, 0, p] for p in range(Xemb_.shape[2])}
                Xout, varsel_wgts = self.varsel(Xin)  # [B, D], [B, I+1]
                Xout = self.layer_norm3(Xout)  # B, D
                wgts.append(varsel_wgts)
                Xemb = Xout.unsqueeze(1)
        yemb = torch.stack(yemb, 1)  # B, L, D
        wgts = torch.stack(wgts, 1).squeeze(2)  # B, L, I+1
        yemb = self.dropout(yemb)
        Y = self.head(yemb)  # B, L, N, H, W
        
        return Y, wgts

class TelNet_KL_ENS(nn.Module):
    def __init__(self, N, H, W, I, D, T, L, drop, latent_dim=32, head=True):
        super(TelNet_KL_ENS, self).__init__()
        self.L = L
        self.latent_dim = latent_dim

        self.auto_emb = nn.Sequential(
            PConv2D(1, D//4, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True),
            PConv2D(D//4, D//2, kernel_size=(2, 2), stride=(2, 2), multi_channel=False, return_mask=True),
            PConv2D(D//2, D, kernel_size=(H//4, W//4), stride=(H//4, W//4), multi_channel=False, return_mask=False)
        )
        self.cov_emb = nn.ModuleList([nn.Linear(1, D, False) for _ in range(I)])
        self.static_emb = nn.Linear(12, D, False)
        self.varsel = VariableSelectionNetwork({f'{i}':D for i in range(I+1)}, D, 
                                               input_embedding_flags={f'{i}':True for i in range(I+1)}, 
                                               dropout=0.)
        self.layer_norm1 = nn.LayerNorm(D)
        # self.fc_encoder = nn.Linear(D, D//2)
        self.fc_encoder = nn.Sequential(
            nn.Linear(D, D//2),
            # nn.Linear(D//2, D//4)
        )
        self.fc_decoder = nn.Sequential(
            nn.Linear(latent_dim, D//2), 
            # nn.Linear(D//4, D//2),
            nn.Linear(D//2, D)
        )
        self.lstm_decoder = nn.LSTM(D, D, 1, batch_first=True, dropout=0.)
        self.dropout = nn.Dropout(drop)
        self.layer_norm2 = nn.LayerNorm(D)
        self.layer_norm3 = nn.LayerNorm(D)
        self.layer_norm4 = nn.LayerNorm(D)
        self.fc_mu = nn.Linear(D//2, latent_dim)
        self.fc_logvar = nn.Linear(D//2, latent_dim)
        if head:
            self.head = nn.Sequential(
                nn.Linear(D, N*H*W),
                nn.Unflatten(-1, (N, H, W))
            )
        else:
            self.head = nn.Identity()
        self.init_weights()

    def init_weights(self, scale=1.):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.trunc_normal_(param, std=scale)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def sample_isotropic_gaussian_noise(self, shape, alpha=0.5):
        noise = torch.randn(shape) * alpha
        return noise.to(next(self.parameters()).device)
    
    def forward(self, X, xmask, sample=True, perturb=False):
        Xauto, Xcov, Xstatic = X
        B, T, H, W = Xauto.shape
        _, _, I = Xcov.shape

        xmask = xmask[0:1, 0:1]
        Xstatic = torch.stack([torch.roll(Xstatic, i, 1) for i in range(-T+1, self.L+1)], 1)
        Xstatic = self.static_emb(Xstatic.view(B*(T+self.L), -1)).view(B, T+self.L, -1)
        Xstatic_lag = Xstatic[:, :T]
        Xstatic_lead = Xstatic[:, T:]
        Xstatic_lead = self.dropout(Xstatic_lead)
        Xstatic_lag = self.dropout(Xstatic_lag)

        Xauto_emb = []
        for t in range(T):
            Xout = self.auto_emb((Xauto[:, t:t+1], xmask))
            Xauto_emb.append(Xout.squeeze((2, 3)))
        Xauto_emb = torch.stack(Xauto_emb, 1)
        Xauto_emb = self.dropout(Xauto_emb)  # B, T, I+1, D

        Xcov_emb = []
        for i in range(I):
            Xcov_emb_i = []
            for t in range(T):
                Xout = self.cov_emb[i](Xcov[:, t:t+1, i])
                Xcov_emb_i.append(Xout)
            Xcov_emb.append(torch.stack(Xcov_emb_i, 1))
        Xcov_emb = torch.stack(Xcov_emb, 2)
        Xcov_emb = self.dropout(Xcov_emb)
        Xemb = torch.concat((Xauto_emb[:, :, None], Xcov_emb), 2)  # B, T, I+1, D
        Xemb = self.layer_norm1(Xemb)  # B, T, I+1, D

        # First pass into the decoder
        Xsel = []
        for t in range(T):
            Xin = {f'{p}': Xemb[:, t, p] + Xstatic_lag[:, t] for p in range(Xemb.shape[2])}
            Xout, varsel_wgts = self.varsel(Xin)
            Xsel.append(Xout)
        Xemb = torch.stack(Xsel, 1)  # B, T, D
        Xemb = self.layer_norm2(Xemb)  # B, T, D
        Xemb = self.dropout(Xemb)
        Xemb, _ = self.lstm_decoder(Xemb)
        Xemb = self.layer_norm3(Xemb[:, -1])  # B, D
        
        Xemb = self.fc_encoder(Xemb)  # B, D//4
        # Variational latent space
        mu = self.fc_mu(Xemb)  # B, Dlatent
        logvar = self.fc_logvar(Xemb)  # B, Dlatent
        yemb = []
        for l in range(self.L):
            if sample:
                z = self.reparameterize(mu, logvar)  # B, Dlatent
            else:
                z = mu
            if perturb:
                z += self.sample_isotropic_gaussian_noise(z.shape, alpha=0.5)  # B, Dlatent
            z = self.dropout(z)
            ydec = self.fc_decoder(z)  # B, D
            ydec = self.layer_norm4(ydec)
            ydec = ydec + Xstatic_lead[:, l]  # B, D
            yemb.append(ydec)
        yemb = torch.stack(yemb, 1)  # B, L, D
        yemb = self.dropout(yemb)
        Y = self.head(yemb)
        wgts = varsel_wgts.repeat_interleave(self.L, dim=1)
        return Y, wgts, mu, logvar
