import math 
import torch
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import librosa
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from torch.nn.parameter import Parameter
from functools import partial
from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.block import Block
from mamba_ssm.models.mixer_seq_simple import _init_weights
from mamba_ssm.ops.triton.layer_norm import RMSNorm
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.rnn import LSTM, GRU
from torch.nn.modules.normalization import LayerNorm
from torch.nn.modules.normalization import GroupNorm
from torch.nn.modules.container import ModuleList
import copy
import matplotlib.pyplot as plt
from utils.utils_bsrnn import *
from thop import profile
from spikingjelly.activation_based.neuron import (
    LIFNode, IFNode, ParametricLIFNode,
)
from spikingjelly.activation_based import functional
from spikingjelly.activation_based import neuron, functional, layer, surrogate
import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
import pdb
from spikingjelly.activation_based.layer import  MultiDimensionalAttention
from math import sqrt
v_th = 0.05
alpha = 1 / (2 ** 0.5)

def plot_complex_spectrum(x, title):
    magnitude = torch.abs(x)          # 幅度谱 |x|
    magnitude_db = 20 * torch.log10(magnitude + 1e-8)  # 转换为 dB
    phase = torch.angle(x)            # 相位谱（弧度）

    # 转换为 NumPy（如果张量在 GPU 上）
    magnitude_db = magnitude_db.cpu().numpy().squeeze(0)
    phase = phase.cpu().numpy().squeeze(0)

    # 绘制幅度谱
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(
        magnitude_db,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        #extent=[0, T, 0, F],  # 调整时间 (T) 和频率 (F) 轴范围
    )
    plt.colorbar(label="Magnitude (dB)")
    plt.title(f"{title} - Magnitude")
    plt.xlabel("Time Frame")
    plt.ylabel("Frequency Bin")

    # 绘制相位谱
    plt.subplot(1, 2, 2)
    plt.imshow(
        phase,
        aspect="auto",
        origin="lower",
        cmap="twilight",      # 适合相位的颜色映射
        #extent=[0, T, 0, F],
    )
    plt.colorbar(label="Phase (radians)")
    plt.title(f"{title} - Phase")
    plt.xlabel("Time Frame")
    plt.ylabel("Frequency Bin")

    plt.tight_layout()
    plt.show()
    plt.savefig(f"{title} .png")


class SPMase_net(nn.Module):
    def __init__(self,channels=64,num_mamba=4,inp_channels=2, out_channels=2, dim=24, en_num_blocks=[1,1,2,2], de_num_blocks=[1,1,2,2],
                 bias=False, T=1
                 ):
        super(SPMase_net, self).__init__()
        #functional.reset_net()
        #self.conv=nn.Conv2d(in_channels=2, out_channels=48, kernel_size=(1, 1))
        #ANN分支
        self.num_mamba=num_mamba
        self.band_split = BandSplit(channels=64)
        #self.band_split_meg = BandSplit_meg(channels=channels)
        self.en_ri = dense_encoder()#b 64 t 31
        #self.en_mag = dense_encoder_mag()#b 64 t 31
        self.tfmamba_block=TFMamba_block(128,2,1,6)
        #self.tfmamba_block_mag = TFMamba_block(128,2,1,6)
        #self.de1 = dense_decoder()
        #self.de2 = dense_decoder()
        #self.de_mag_mask = dense_decoder_masking()
        self.mask_decoder = MaskDecoder(channels=channels)

        #SNN分支
        functional.set_backend(self, backend='cupy')
        functional.set_step_mode(self, step_mode='m')

        self.T = T
        self.patch_embed = OverlapPatchEmbed(in_c=inp_channels, embed_dim=dim)
        self.encoder_level1 = nn.Sequential(
            *[Spiking_Residual_Block(dim=dim * 1) for i in range(en_num_blocks[0])])

        self.down1_2 = DownSampling(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(en_num_blocks[1])])

        self.down2_3 = DownSampling(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 2)) for i in range(en_num_blocks[2])])

        self.decoder_level3 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 2)) for i in range(de_num_blocks[2])])

        self.up3_2 = UpSampling(int(dim * 2 ** 2))  ## From Level 3 to Level 2

        self.reduce_chan_level2 = nn.Sequential(
            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias, step_mode='m'),
            layer.GroupNorm(num_groups=1,num_channels=dim * 2 ** 1, eps = 1e-5,affine = True,step_mode='m')
            #layer.ThresholdDependentBatchNorm2d(num_features=int(dim * 2 ** 1), alpha=alpha, v_th=v_th),
        )

        self.decoder_level2 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(de_num_blocks[1])])

        self.up2_1 = UpSampling(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.decoder_level1 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(de_num_blocks[0])])

        self.refinement = Feature_Refinement_Block(channel=int(dim * 2 ** 1), reduction=8)

        self.output = nn.Sequential(
            nn.Conv2d(in_channels=int(dim * 2 ** 1), out_channels=out_channels, kernel_size=3, stride=1,
                      padding=1)
        )
        #inter模块
        self.lin1_1 = nn.Linear(64,24)
        self.lin1_2 = nn.Linear(161,80)
        self.lin1_3 = nn.Linear(20,80)
        self.lin1_4 = nn.Linear(80,161)
        self.lin1_5 = nn.Linear(80,20)
        self.lin1_6 = nn.Linear(24,64)
        self.interaction1 = interctiona(24, normsize=80)

        self.lin2_1 = nn.Linear(64,48)
        self.lin2_2 = nn.Linear(81,20)
        self.lin2_3 = nn.Linear(20,81)
        self.lin2_4 = nn.Linear(48,64)
        self.interaction2 = interctiona(48, normsize=20)

        self.lin3_1 = nn.Linear(64,48)
        self.lin3_2 = nn.Linear(20,81)
        self.lin3_3 = nn.Linear(48,64)
        self.lin3_4 = nn.Linear(81,20)
        self.interaction3 = interctiona(48, normsize=81)


        self.interaction4 = interctiona(64, normsize=20)
        #信息融合
        self.aqs = Multi_CrossAttention() 
        self.sqa = Multi_CrossAttention() 
        #self.A_W = nn.Linear(4, 2)
        #self.S_W = nn.Linear(4, 2)
        #self.AS_W = nn.Linear(4, 2)

        #self.lin = nn.Linear(48, 2)
        #self.tanh = nn.Tanh()
        #self.softmax = nn.Softmax(dim=-1)
        #self.sigmiod = nn.Sigmoid()
        #functional.reset_net(self.snn)
    def forward(self,x):
        #x = torch.view_as_real(x)#bft2如果为复数张量对其保持不变
        #xmag = torch.norm(x,dim=3)#bft
        #print(x.shape)
        x_merge = self.band_split(x).transpose(1,2)#btnk->bntk b 64 t 20
        #x_merge_meg = self.band_split_meg(xmag).transpose(1,2)#b 64 t 20
        B, N, T, K = x_merge.shape

        short = x.clone()
        #print(short.shape)#[1, 161, 435, 2]#b f t c
        ############ Repeat Feature  ################
        if len(x.shape) < 5:
            y = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)
        #print(x.shape)#[4, 8, 161, 435, 2]
        y=y.permute(0,1,4,2,3)
        #[4,8,2,161,453]
        inp_enc_level1 = self.patch_embed(y)
        #print(inp_enc_level1.shape)#[2, 2, 24, 161, 351]
        #pdb.set_trace()
        
        inter1_1 = inp_enc_level1.mean(0)#[2, 24, 161, 370]
        inter1_1 = inter1_1.transpose(2,3)
        inter1_1 = self.lin1_2(inter1_1)#[2, 24, 370, 80]
        #print(inter1_1.shape)
        #pdb.set_trace()

        inter1_2 = self.lin1_3(x_merge)#[2, 64, 370, 80]
        inter1_2 = inter1_2.transpose(1,3)#[2, 80, 370, 24]
        inter1_2 = self.lin1_1(inter1_2)
        inter1_2 = inter1_2.transpose(1,3)#[2, 24, 370, 80]
        
        #inter1
        inter_out = self.interaction1(inter1_1,inter1_2)#[2, 24, 370, 80]

        #转snn
        inter_out1 = self.lin1_4(inter_out)
        inter_snn = (inter_out1.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1).transpose(3,4)#[2, 2, 24, 161, 370]
        snn1 = inter_snn+inp_enc_level1

        #转ann
        inter_ann = self.lin1_5(inter_out)#[2, 24, 370, 20]
        inter_ann = inter_ann.transpose(1,3)
        inter_ann = self.lin1_6(inter_ann)
        inter_ann = inter_ann.transpose(1,3)#[2, 64, 370, 20]
        
        functional.reset_net(self.encoder_level1)
        out_enc_level1 = self.encoder_level1(snn1)#[2, 2, 24, 161, 370]
        #print(out_enc_level1.shape)#[4, 1, 24, 161, 351]t b c f t
        #pdb.set_trace()

        #x_mag_en = self.en_mag(x_merge_meg,x_merge)#入：b 64 t 31；出：b 64 t 31
        x_ri_en = self.en_ri(x_merge,inter_ann)#入：b 64 t 20；出：b 64 t 20

        functional.reset_net(self.down1_2)
        inp_enc_level2 = self.down1_2(out_enc_level1)
        functional.reset_net(self.encoder_level2)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)#[2, 2, 48, 81, 370]


        #interaction2
        inter2_1 = out_enc_level2.mean(0)#2, 48, 81, 370
        inter2_1 = inter2_1.transpose(2,3)
        inter2_1 = self.lin2_2(inter2_1)#[2, 48, 370, 20]

        inter2_2 = x_ri_en.transpose(1,3)
        inter2_2 = self.lin2_1(inter2_2)
        inter2_2 = inter2_2.transpose(1,3)#[2, 48, 370, 20]

        #####
        inter_out_2 = self.interaction2(inter2_1,inter2_2)#[2, 48, 370, 20]

        inter_out2 = self.lin2_3(inter_out_2)#[2, 48, 370, 81]
        inter_snn2 = (inter_out2.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1).transpose(3,4)#[2, 2, 48, 81, 370]
        snn2 = inter_snn2+out_enc_level2 #[2, 2, 48, 81, 370]

        inter_ann2 = inter_out_2.transpose(1,3)
        inter_ann2 = self.lin2_4(inter_ann2)
        inter_ann2 = inter_ann2.transpose(1,3)

        functional.reset_net(self.down2_3)
        inp_enc_level3 = self.down2_3(snn2)
        functional.reset_net(self.encoder_level3)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)#[2, 2, 96, 41, 370]
       
        x_ri = self.tfmamba_block(x_ri_en,inter_ann2) #入：b 64 t 31 出：[2, 64, 370, 20]
        #

        functional.reset_net(self.decoder_level3)
        out_dec_level3 = self.decoder_level3(out_enc_level3)
        functional.reset_net(self.up3_2)
        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], dim=2)
        functional.reset_net(self.reduce_chan_level2)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)#[2, 2, 48, 81, 370]

        #inter3 
        inter3_1 = inp_dec_level2.mean(0)#[2, 48, 81, 370]
        inter3_1 = inter3_1.transpose(2,3)#[2, 48, 370, 81]
        

        inter3_2 = self.lin3_2(x_ri)#[2, 64, 370, 81]
        inter3_2 = inter3_2.transpose(1,3)#[2, 81, 370, 64]
        inter3_2 = self.lin3_1(inter3_2)#[2, 81, 370, 48]
        inter3_2 = inter3_2.transpose(1,3)#[2, 48, 370, 81]
        
        inter_out_3 = self.interaction3(inter3_1,inter3_2)#[2, 48, 370, 81]

        inter_snn3 = (inter_out_3.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1).transpose(3,4)
        #[2, 2, 48, 81, 370]
        snn3 = inp_dec_level2+inter_snn3

        inter_ann3 = self.lin3_4(inter_out_3)#[2, 48, 370, 20]
        inter_ann3 = inter_ann3.transpose(1,3)
        inter_ann3 = self.lin3_3(inter_ann3)
        inter_ann3 = inter_ann3.transpose(1,3)#[2, 64, 370, 20]
        ann3 = self.interaction4(x_ri,inter_ann3)#[2, 64, 370, 20]

        functional.reset_net(self.decoder_level2)
        out_dec_level2 = self.decoder_level2(snn3)
        functional.reset_net(self.up2_1)
        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], dim=2)
        functional.reset_net(self.decoder_level1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        #[2, 2, 48, 161, 370]

        x_com_mask_out = self.mask_decoder(ann3)#[2, 161, 370, 2]

        ############ Image Reconstruction  ################
        out_dec_level1 = self.refinement(out_dec_level1.mean(0))
        out_dec_level1 = self.output(out_dec_level1)
        #print(out_dec_level1)
        #out_dec_level1 = (self.output(out_dec_level1)) + short1
        out_dec_level1 = out_dec_level1.permute(0,2,3,1)

        #out_end = x_com_mask_out+out_dec_level1
     

        B,F,T,C = x_com_mask_out.shape
        x_ann = x_com_mask_out.transpose(1, 2).contiguous().view(B*T, F, C)#[740, 161, 2]
        x_snn = out_dec_level1.transpose(1, 2).contiguous().view(B*T, F, C)#[740, 161, 2]
        
        x_1 = self.aqs(x_ann,x_snn)#[740, 161, 2]]
        x_2 = self.sqa(x_snn,x_ann)
        #print(x_1.shape)
        #pdb.set_trace()
        x_1 = x_1.view([B, T, F, C])#[2, 370, 161, 2]
        x_2 = x_1.view([B, T, F, C])
        #print(x_1.shape)
        #pdb.set_trace()
        x_1 = x_1.transpose(1, 2).contiguous()
        x_2 = x_2.transpose(1, 2).contiguous()
        ann = x_com_mask_out + x_1
        snn = out_dec_level1 + x_2#[2, 161, 370, 2]
        

        ann1 = ann.permute(0, 1, 2, 3).contiguous().view(B*F, T, C)#
        snn1 = snn.permute(0, 1, 2, 3).contiguous().view(B*F, T, C)
        #print(ann1.shape)
        #pdb.set_trace()
        x_3 = self.aqs(ann1,snn1)  #[483, 370, 2]
        x_4 = self.sqa(snn1,ann1) 
        x_3 = x_3.view([B, F, T, C]) + x_com_mask_out
        x_4 = x_4.view([B, F, T, C]) + out_dec_level1
        out_end = x_3 + x_4#[2, 161, 370, 2]
        out =  out_end*x


        #print(out_dec_level1.shape)
        #pdb.set_trace()
        #print(out.shape)
        return out

class CalculateAttention(nn.Module):
    def __init__(self):
        super(CalculateAttention, self).__init__()

    def forward(self, Q, K, V):
        attention = torch.matmul(Q, torch.transpose(K, -1, -2))
        # use mask
        attention = torch.softmax(attention / torch.sqrt(torch.tensor(K.size(-1))), dim=-1)
        attention = torch.matmul(attention, V)
        return attention


class Multi_CrossAttention(nn.Module):
    """
    forward时，第一个参数用于计算query，第二个参数用于计算key和value
    """
    def __init__(self):
        super(Multi_CrossAttention, self).__init__()


        self.hidden_size = 2  # 输入维度
        self.all_head_size = 2  # 输出维度
        self.num_heads = 2  # 注意头的数量
        self.h_size = self.all_head_size // self.num_heads

        # W_Q,W_K,W_V (hidden_size,all_head_size)
        self.linear_q = nn.Linear(self.hidden_size, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(self.hidden_size, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(self.hidden_size, self.all_head_size, bias=False)
        self.linear_output = nn.Linear(self.all_head_size, self.hidden_size)

        # normalization
        self.norm = sqrt(self.all_head_size)

    def print(self):
        print(self.hidden_size, self.all_head_size)
        print(self.linear_k, self.linear_q, self.linear_v)

    def forward(self, x, y):

        batch_size = x.size(0)
        # (B, S, D) -proj-> (B, S, D) -split-> (B, S, H, W) -trans-> (B, H, S, W)

        # q_s: [batch_size, num_heads, seq_length, h_size]
        q_s = self.linear_q(x).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        # k_s: [batch_size, num_heads, seq_length, h_size]
        k_s = self.linear_k(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        # v_s: [batch_size, num_heads, seq_length, h_size]
        v_s = self.linear_v(y).view(batch_size, -1, self.num_heads, self.h_size).transpose(1, 2)

        attention = CalculateAttention()(q_s, k_s, v_s)
        # attention : [batch_size , seq_length , num_heads * h_size]
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.h_size)

        # output : [batch_size , seq_length , hidden_size]
        output = self.linear_output(attention)

        return output

class Mamba_branch(nn.Module):
    def __init__(self,
                 channels=64,
                 num_mamba=4
                 ):
        super(Mamba_branch, self).__init__()
        self.num_mamba=num_mamba
        self.band_split = BandSplit(channels=64)
        #self.band_split_meg = BandSplit_meg(channels=channels)
        self.en_ri = dense_encoder()#b 64 t 31
        #self.en_mag = dense_encoder_mag()#b 64 t 31
        self.tfmamba_block=TFMamba_block(128,2,1,6)
        #self.tfmamba_block_mag = TFMamba_block(128,2,1,6)
        #self.de1 = dense_decoder()
        #self.de2 = dense_decoder()
        #self.de_mag_mask = dense_decoder_masking()
        self.mask_decoder = MaskDecoder(channels=channels)
        #self.interaction_input = interction(input_size =channels , normsize=20)
    
    def forward(self,x):
        #x = torch.view_as_real(x)#bft2如果为复数张量对其保持不变
        #xmag = torch.norm(x,dim=3)#bft
        x_merge = self.band_split(x).transpose(1,2)#btnk->bntk b 64 t 31
        #x_merge_meg = self.band_split_meg(xmag).transpose(1,2)#b 64 t 20
        B, N, T, K = x_merge.shape
        #x_mag_en = self.en_mag(x_merge_meg,x_merge)#入：b 64 t 31；出：b 64 t 31
        x_ri_en = self.en_ri(x_merge,x_merge)#入：b 64 t 31；出：b 64 t 31
        x_ri = self.tfmamba_block(x_ri_en,x_merge) #入：b 64 t 31
        #x_mag = self.tfmamba_block_mag(x_mag_en,x_ri_en)#入：b 64 t 31
        #x_mag_mask = self.de_mag_mask(x_ri)
        #x_ri = (x_ri  * x_mag_mask)+x_ri
        #x_com =(x_ri+x_mag)/2
        x_com_mask_out = self.mask_decoder(x_ri)#bft2
        #x_com = torch.view_as_complex(x_com)
        #x = torch.view_as_complex(x)
        x_out = x* x_com_mask_out#bft2
        return x_out

class Spiking_branch(nn.Module):
    def __init__(self, inp_channels=2, out_channels=2, dim=24, en_num_blocks=[1,1,2,2], de_num_blocks=[1,1,2,2],
                 bias=False, T=2):
        super(Spiking_branch, self).__init__()

        functional.set_backend(self, backend='cupy')
        functional.set_step_mode(self, step_mode='m')

        self.T = T
        self.patch_embed = OverlapPatchEmbed(in_c=inp_channels, embed_dim=dim)
        self.encoder_level1 = nn.Sequential(
            *[Spiking_Residual_Block(dim=dim * 1) for i in range(en_num_blocks[0])])

        self.down1_2 = DownSampling(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(en_num_blocks[1])])

        self.down2_3 = DownSampling(int(dim * 2 ** 1))  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 2)) for i in range(en_num_blocks[2])])

        self.decoder_level3 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 2)) for i in range(de_num_blocks[2])])

        self.up3_2 = UpSampling(int(dim * 2 ** 2))  ## From Level 3 to Level 2

        self.reduce_chan_level2 = nn.Sequential(
            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias, step_mode='m'),
            layer.GroupNorm(num_groups=1,num_channels=dim * 2 ** 1, eps = 1e-5,affine = True,step_mode='m')
            #layer.ThresholdDependentBatchNorm2d(num_features=int(dim * 2 ** 1), alpha=alpha, v_th=v_th),
        )

        self.decoder_level2 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(de_num_blocks[1])])

        self.up2_1 = UpSampling(int(dim * 2 ** 1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.decoder_level1 = nn.Sequential(*[
            Spiking_Residual_Block(dim=int(dim * 2 ** 1)) for i in range(de_num_blocks[0])])

        self.refinement = Feature_Refinement_Block(channel=int(dim * 2 ** 1), reduction=8)

        self.output = nn.Sequential(
            nn.Conv2d(in_channels=int(dim * 2 ** 1), out_channels=out_channels, kernel_size=3, stride=1,
                      padding=1)
        )

    def forward(self, x):
        short = x.clone()
        #print(short.shape)#[1, 161, 435, 2]#b f t c
        ############ Repeat Feature  ################
        if len(x.shape) < 5:
            x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1, 1)
        #print(x.shape)#[4, 8, 161, 435, 2]
        x=x.permute(0,1,4,2,3)
        #[4,8,2,161,453]
        inp_enc_level1 = self.patch_embed(x)
        #print(inp_enc_level1.shape)#[4, 1, 24, 161, 351]
        #pdb.set_trace()

        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        #print(out_enc_level1.shape)#[4, 1, 24, 161, 351]t b c f t
        #pdb.set_trace()

        inp_enc_level2 = self.down1_2(out_enc_level1)
        #print(inp_enc_level2.shape)
        #[4, 1, 48, 81, 351]
        #pdb.set_trace()

        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        #print(out_enc_level2.shape)
        #[4, 1, 48, 81, 351]
        #pdb.set_trace()
 
        inp_enc_level3 = self.down2_3(out_enc_level2)
        #print(inp_enc_level3.shape)#4, 1, 96, 41, 351
        #pdb.set_trace()
        out_enc_level3 = self.encoder_level3(inp_enc_level3)
        #print(out_enc_level3.shape)#4, 1, 96, 41, 351
        #pdb.set_trace()

        out_dec_level3 = self.decoder_level3(out_enc_level3)
        #print(out_dec_level3.shape)
        #[4, 1, 96, 41, 351]
        #pdb.set_trace()

        inp_dec_level2 = self.up3_2(out_dec_level3)
        #print(inp_dec_level2.shape)#4, 1, 48, 81, 351
        #pdb.set_trace()
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], dim=2)
        #print(inp_dec_level2.shape)#[4, 1, 96, 81, 351]
        #pdb.set_trace()

        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        #print(inp_dec_level2.shape)#[4, 1, 48, 81, 351]
        #pdb.set_trace()
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        #print(out_dec_level2.shape)#[4, 1, 48, 161, 351]
        #pdb.set_trace()

        inp_dec_level1 = self.up2_1(out_dec_level2)
        #print(inp_dec_level1.shape)#[4, 1, 24, 161, 351]
        #pdb.set_trace()
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], dim=2)
        #print(inp_dec_level1.shape)#[4, 1, 48, 161, 351]
        #pdb.set_trace()
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        #print(out_dec_level1.shape)#[4, 1, 48, 161, 351]
        #pdb.set_trace()

        ############ Image Reconstruction  ################
        out_dec_level1 = self.refinement(out_dec_level1.mean(0))
        #print(out_dec_level1.shape)#[1, 48, 161, 351]
        #pdb.set_trace()
        short1=short.permute(0,3,1,2)
        #print(out_dec_level1)
        out_dec_level1 = (self.output(out_dec_level1)) + short1
        out_dec_level1 = out_dec_level1.permute(0,2,3,1)
        #print(out_dec_level1.shape)#b f t 2
        #pdb.set_trace()
        #out = out_dec_level1*short
        #print(out)
        #pdb.set_trace()
        return out_dec_level1



class Feature_Refinement_Block(nn.Module):  
    def __init__(self, channel, reduction):
        super(Feature_Refinement_Block, self).__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),#自适应平均池化
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid()
        )
        self.sa = nn.Sequential(
            nn.Conv2d(channel, channel, 3, 1, 1),
            nn.Conv2d(channel, channel // 8, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // 8, channel, 3, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        a = self.ca(x)
        t = self.sa(x)
        s = torch.mul((1 - t), a) + torch.mul(t, x)
        return s


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=2, embed_dim=32, spike_mode="lif", LayerNorm_type='WithBias', bias=False):
        super(OverlapPatchEmbed, self).__init__()
        functional.set_step_mode(self, step_mode='m')
        self.proj = layer.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias,step_mode='m')

    def forward(self, x):
        x = self.proj(x)

        return x


class Spiking_Residual_Block(nn.Module):
    def __init__(self, dim):
        super(Spiking_Residual_Block, self).__init__()
        functional.set_step_mode(self, step_mode='m')
        self.residual = nn.Sequential(
            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False, step_mode='m'),
            layer.GroupNorm(num_groups=1,num_channels=dim, eps = 1e-5,affine = True,step_mode='m'),

            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False,
                         step_mode='m'),
            layer.GroupNorm(num_groups=1,num_channels=dim, eps = 1e-5,affine = True,step_mode='m'),
            #layer.ThresholdDependentBatchNorm1d(num_features=dim, alpha=alpha, v_th=v_th * 0.2, affine=True),
        )
        self.shortcut = nn.Sequential(
            layer.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,bias=False, step_mode='m'),
            layer.GroupNorm(num_groups=1,num_channels=dim, eps = 1e-5,affine = True,step_mode='m'),
            #layer.ThresholdDependentBatchNorm1d(num_features=dim, alpha=alpha,v_th=v_th, affine=True),
        )
        #self.attn = MultiDimensionalAttention(T=4, reduction_t=4, reduction_c=16, kernel_size=3, C=dim)

    def forward(self, x):
        shortcut = torch.clone(x)
        out = self.residual(x) + self.shortcut(x)+shortcut
        #out = self.attn(out) + shortcut
        return out


class DownSampling(nn.Module):
    def __init__(self, dim):
        super(DownSampling, self).__init__()
        functional.set_step_mode(self, step_mode='m')
        self.maxpool_conv = nn.Sequential(
            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.Conv2d(dim, dim * 2, kernel_size=3, stride=(2,1), padding=1, step_mode='m', bias=False),
            layer.GroupNorm(num_groups=1,num_channels=dim * 2, eps = 1e-5,affine = True,step_mode='m')
            #layer.ThresholdDependentBatchNorm2d(alpha=alpha, v_th=v_th, num_features=dim * 2,affine=True),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class UpSampling(nn.Module):
    def __init__(self, dim):
        super(UpSampling, self).__init__()
        self.scale_factor = 1
        self.up = nn.Sequential(
            LIFNode(v_threshold=v_th, backend='cupy', step_mode='m', decay_input=False),
            layer.ConvTranspose2d(dim, dim // 2, kernel_size=3, stride=(2,1), padding=1, step_mode='m', bias=False),
            layer.GroupNorm(num_groups=1,num_channels=dim//2, eps = 1e-5,affine = True,step_mode='m')
            #layer.ThresholdDependentBatchNorm2d(alpha=alpha, v_th=v_th, num_features=dim //, affine=True),
        )

    def forward(self, input):
        temp = torch.zeros((input.shape[0], input.shape[1], input.shape[2], input.shape[3] * 2,
                            input.shape[4] *self.scale_factor)).cuda()
        # print(temp.device,'-----')
        '''
        output = []
        for i in range(input.shape[0]):
            # temp[i] = self.up(input[i])
            # print(input[i].shape)
            temp[i] = F.interpolate(input[i], scale_factor=self.scale_factor, mode='bilinear')
            # print(temp.shape)
            output.append(temp[i])
        out = torch.stack(output, dim=0)
        '''
        return self.up(input)


class BandSplit(nn.Module):
    def __init__(self, channels=64):#通道数
        super(BandSplit, self).__init__()
        self.band = torch.Tensor([
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,     17])
        '''
        [
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,     17]
        '''
        for i in range(len(self.band)):#通过循环遍历了 band 张量中的每个元素。
            setattr(self, 'norm{}'.format(i + 1), nn.LayerNorm(int(self.band[i]*2)))
            setattr(self, 'fc{}'.format(i + 1), nn.Linear(int(self.band[i]*2),64))
            #接受输入特征的维度为 self.band[i]*2，输出特征的维度为 channels

    def forward(self, x):#bft2
        hz_band = 0# 初始化频率带的起始位置为0。
        x = x.transpose(1,2)#时间维度和频率维度进行交换。这样做是为了方便后续对频率维度进行分割。btf2
        for i in range(len(self.band)):# 使用循环遍历模型中的每个频率带。
            x_band = x[:,:,hz_band:hz_band+int(self.band[i]),:]#x_band 是一个切片，它的维度是 [batch_size, time_steps, frequency_range, num_channels]
            x_band = torch.reshape(x_band,[x_band.size(0),x_band.size(1),x_band.size(2)*x_band.size(3)])#btf*2
            #print(x_band.shape)[4, 801, 4]
            out = getattr(self, 'norm{}'.format(i + 1))(x_band)#btf*2
            #print(out.shape)4, 801, 4
            out = getattr(self, 'fc{}'.format(i + 1))(out)#bt64
            #print (out.shape)4, 801, 64
           
            if i == 0:
                z = out.unsqueeze(3)
                #: 将输出结果 out 在第四个维度上增加一个维度，用 unsqueeze 函数实现。
                #这样做是为了保持 z 的维度与后续频率带的输出一致。bt64 0
            else: 
                z = torch.cat((z,out.unsqueeze(3)),dim=3)
            hz_band = hz_band+int(self.band[i])
            #返回拼接后的结果 z，它包含了每个频率带内处理后的数据。
            #这个输出可以用于进一步的处理或者作为模型的最终输出。
        return z#bt64k

class BandSplit_meg(nn.Module):
    def __init__(self, channels=64):#通道数
        super(BandSplit_meg, self).__init__()
        self.band = torch.Tensor([
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,     17])
        '''
        [
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,     17]
        '''
        for i in range(len(self.band)):#通过循环遍历了 band 张量中的每个元素。
            setattr(self, 'norm{}'.format(i + 1), nn.LayerNorm(int(self.band[i])))
            setattr(self, 'fc{}'.format(i + 1), nn.Linear(int(self.band[i]),64,dtype=torch.float32))
            #接受输入特征的维度为 self.band[i]*2，输出特征的维度为 channels

    def forward(self, x):#bft
        hz_band = 0# 初始化频率带的起始位置为0。
        x = x.transpose(1,2)#时间维度和频率维度进行交换。这样做是为了方便后续对频率维度进行分割。btf
        for i in range(len(self.band)):# 使用循环遍历模型中的每个频率带。
            x_band = x[:,:,hz_band:hz_band+int(self.band[i])]#x_band 是一个切片，它的维度是 [batch_size, time_steps, frequency_range, num_channels]
            x_band = torch.reshape(x_band,[x_band.size(0),x_band.size(1),x_band.size(2)])#btf
            out = getattr(self, 'norm{}'.format(i + 1))(x_band)#b t f
            out = getattr(self, 'fc{}'.format(i + 1))(out)#btf->bt64
            if i == 0:
                z = out.unsqueeze(3)
                #: 将输出结果 out 在第四个维度上增加一个维度，用 unsqueeze 函数实现。
                #这样做是为了保持 z 的维度与后续频率带的输出一致。bt64 0
            else: 
                z = torch.cat((z,out.unsqueeze(3)),dim=3)
            hz_band = hz_band+int(self.band[i])
            #返回拼接后的结果 z，它包含了每个频率带内处理后的数据。
            #这个输出可以用于进一步的处理或者作为模型的最终输出。
        return z#bt64k  


class MambaEncoder(nn.Module):#self.t_mambas.append(MambaEncoder(input_size//2,1,False))
    def __init__(self, d_model, bidirectional, dropout = 0, activation = "relu"):
        super(MambaEncoder,self).__init__()
        self.mambablock = Mamba_block(d_model,1,bidirectional=bidirectional)
        self.gru = GRU(d_model, d_model*2, 1, bidirectional=bidirectional)
        self.dropout = Dropout(dropout)
        if bidirectional:
            self.linear2 = Linear(d_model*2*2, d_model)
        else:
            self.linear2 = Linear(d_model*2, d_model)
        if bidirectional:
            self.linear3 = Linear(d_model*2,d_model)
        else:
            self.linear3 = Linear(d_model, d_model)
        
        self.norm3 = LayerNorm(d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(MambaEncoder, self).__setstate__(state)
    
    def forward(self, src):#b*t f c

        src1 = self.mambablock(src)
        src2 = self.linear3(src1)
        src = src2+src
        '''
        src_norm = self.norm3(src)
        src2 = self.mambablock(src_norm)
        src2 = self.linear3(src2)
        #[1602, 20, 64]
        src = src + src2
        src = self.norm1(src)
        
        #[1602, 20, 64]

        self.gru.flatten_parameters()
        out, h_n = self.gru(src)
        #[1602, 20, 256]
        del h_n
        src2 = self.linear2(self.activation(out))
        #[1602, 20, 64]
        src = src + src2
        #[1602, 20, 64]
        src = self.norm2(src)
        #[1602, 20, 64]
        '''
        return src

class TFMamba_block(nn.Module):#(128,4,1,4)
    def __init__(self,input_size,emb_ks,emb_hs,num,dropout=0):
        super(TFMamba_block, self).__init__()
        self.input_size=input_size
        self.output_size=input_size//2
        self.emb_ks=emb_ks
        self.emb_hs=emb_hs
        self.num = num
        #self.k1 = Parameter(torch.ones(1))
        #self.k2 = Parameter(torch.ones(1))
        #self.norm = nn.LayerNorm(64)
        #self.linear = nn.Linear(64,32,dtype=torch.float32)
        
        self.intra_norm = nn.ModuleList([])#归一化
        self.inter_norm = nn.ModuleList([])
        self.inter_t_mamba = nn.ModuleList([])
        self.intra_f_mamba = nn.ModuleList([])
        self.inter_t_linear = nn.ModuleList([])
        self.intra_f_linear = nn.ModuleList([])
        self.pad = nn.ConstantPad1d((1, 0), value=0.)
        for i in range(num):
            self.intra_norm.append(LayerNormalization4D(64, eps=1e-5))#归一化
            self.inter_norm.append(LayerNormalization4D(64, eps=1e-5))
            self.inter_t_mamba.append(Mamba_block(128, 1, True))
            self.intra_f_mamba.append(Mamba_block(128, 1, True))
            # self.intra_rnn = nn.LSTM(
            #     in_channels, hidden_channels, 1, batch_first=True, bidirectional=True
            # )
            self.inter_t_linear.append(nn.ConvTranspose1d(128 * 2 , 64, emb_hs, stride=emb_hs))
            self.intra_f_linear.append(nn.ConvTranspose1d(128 * 2, 64, emb_ks, stride=emb_hs))
        
        self.interaction_input = interction(input_size = input_size//2, normsize=20)
    def forward(self,input1,input2):
         #有可能输入两支的数据
         #  input --- [B,  C,  T, k]  --- [b, c, dim2, dim1]
        b,c,t,f =input1.shape
        output_list = []
        output = self.interaction_input(input1,input2)
        #4 64 801 20

        B, C, old_T, old_Q = output.shape
        T = math.ceil((old_T - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        Q = math.ceil((old_Q - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        x = F.pad(output, (0, Q - old_Q, 0, T - old_T))

        #b 64 t 31

        for i in range(self.num):
            if i>=1:
                input_ = output_list[-1]
            else:
                input_ = x
            #print (input_.shape)#4, 64, 801, 20
            intra_rnn = self.intra_norm[i](input_)  # [B, C, T, Q]self.intra_norm = LayerNormalization4D(emb_dim, eps=eps)
            #print (intra_rnn.shape)#4, 64, 801, 20
            
            intra_rnn = (
                intra_rnn.transpose(1, 2).contiguous().view(B * T, C, Q)
            )  # [BT, C, Q]
            #print (intra_rnn.shape)#3204, 64, 20
            intra_rnn = F.unfold(
                intra_rnn[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1)
            )  # [BT, C*emb_ks, -1]
            #print (intra_rnn.shape)#3204, 256, 17
            intra_rnn = intra_rnn.transpose(1, 2)  # [BT, -1, C*emb_ ks]
            #print (intra_rnn.shape)#3204, 17, 256
            intra_rnn = self.intra_f_mamba[i](intra_rnn)  # [BT, -1, H]
            #print (intra_rnn.shape)#3204, 17, 512
            intra_rnn = intra_rnn.transpose(1, 2)  # [BT, H, -1]
            #print (intra_rnn.shape)#3204, 512, 17
            intra_rnn = self.intra_f_linear[i](intra_rnn)  # [BT, C, Q]
            #print (intra_rnn.shape)#3204, 64, 20
            intra_rnn = intra_rnn.view([B, T, C, Q])
            #print (intra_rnn.shape)#4, 801, 64, 20
            intra_rnn = intra_rnn.transpose(1, 2).contiguous()  # [B, C, T, Q]
            intra_rnn = intra_rnn + input_  # [B, C, T, Q]
            #print (intra_rnn.shape)#4, 64, 801, 20
            # inter RNN
            input_ = intra_rnn

            inter_rnn = self.inter_norm[i](input_)  # [B, C, T, F]
            #print (inter_rnn.shape)#4, 64, 801, 20
            inter_rnn = (
                inter_rnn.permute(0, 3, 1, 2).contiguous().view(B * Q, C, T)#Q在这里就是表现的频率
            )  # [BF, C, T]
            #print (inter_rnn.shape)#80, 64, 801
            inter_rnn = self.pad(inter_rnn)
            #print (inter_rnn.shape)
            inter_rnn = F.unfold(#可以在一个输入张量上应用滑动窗口，并按指定的步幅和窗口大小展开为一个二维张量
             #最后一个维度（通常是时间或序列维度）上应用滑动窗口卷积。
                inter_rnn[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1),
            ) 
            #print (inter_rnn.shape) # 80, 256, 798
            inter_rnn = inter_rnn.transpose(1, 2)  # [BF, -1, C*emb_ks]
            #print (inter_rnn.shape)#80, 798, 256
            inter_rnn = self.inter_t_mamba[i](inter_rnn)  # [BF, -1, H]
            #print (inter_rnn.shape)#80, 798, 256
            inter_rnn = inter_rnn.transpose(1, 2)  # [BF, H, -1]
            #print (inter_rnn.shape)#80, 256, 798
            inter_rnn = self.inter_t_linear[i](inter_rnn)  # [BF, C, T]
            #print (inter_rnn.shape)#80, 64, 801
            inter_rnn = inter_rnn.view([B, Q, C, T])
            #print (inter_rnn.shape)#4, 20, 64, 801
            inter_rnn = inter_rnn.permute(0, 2, 3, 1).contiguous()  # [B, C, T, Q]
            inter_rnn = inter_rnn + input_  # [B, C, T, Q]
            #print (inter_rnn.shape)#4, 64, 801, 20
            inter_rnn_i = inter_rnn
            output_list.append(inter_rnn_i)

        inter_rnn = inter_rnn[..., :old_T, :old_Q]#通过切片操作保留了特定的时间维度old_T和特征维度old_Q
        #print (inter_rnn.shape)#4, 64, 801, 20
        batch = inter_rnn#b 32 t 31
        #print (batch.shape)#4, 64, 801, 20
        return batch#b c t f


class Mamba_block(nn.Module):
    def __init__(self,in_channels,n_layer = 1,bidirectional = False):
        super(Mamba_block, self).__init__()
        self.forward_blocks = nn.ModuleList([])
        for i in range(n_layer):
            self.forward_blocks.append(
                Block(
                    in_channels,
                    mixer_cls=partial(Mamba, layer_idx=i, d_state=16, d_conv=4, expand=4),
                    mlp_cls=nn.Identity,
                    norm_cls=partial(RMSNorm, eps=1e-5),
                    fused_add_norm=False,
                )
            )
        self.a = 0
        if bidirectional:
            self.a = 1
            self.backward_blocks = nn.ModuleList([])
            for i in range(n_layer):
                self.backward_blocks.append(
                    Block(
                        in_channels,
                        mixer_cls=partial(Mamba, layer_idx=i, d_state=16, d_conv=4, expand=4),
                        mlp_cls=nn.Identity,
                        norm_cls=partial(RMSNorm, eps=1e-5),
                        fused_add_norm=False,
                    )
                )
        self.apply(partial(_init_weights, n_layer = n_layer))


    def forward(self, input):#b*t f c
        for_residual = None
        forward_f = input.clone()#将输入数据 input 克隆了一份，然后赋值给了 forward_f 变量
        for block in self.forward_blocks:
            #print(forward_f.dtype)
            #print(for_residual.dtype)
            forward_f, for_residual = block(forward_f, for_residual, inference_params=None)
        residual = (forward_f + for_residual) if for_residual is not None else forward_f

        if self.a==1:
            back_residual = None
            backward_f = torch.flip(input, [1])
            for block in self.backward_blocks:
                backward_f, back_residual = block(backward_f, back_residual, inference_params=None)
            back_residual = (backward_f + back_residual) if back_residual is not None else backward_f
            back_residual = torch.flip(back_residual, [1])    
            residual = torch.cat([residual, back_residual], -1)
        
        return residual




class dense_encoder(nn.Module):#紧凑型卷积的框架。
    def __init__(self, width =64):
        super(dense_encoder, self).__init__()
        #复值谱的包括实部虚部，所以输入为2输出为1
        #通道已经64了
        self.in_channels = 64
        self.out_channels = 64
        self.width = width
        #这一条是在通道上卷积
        self.inp_conv = nn.Conv2d(in_channels=64, out_channels=self.width, kernel_size=(1, 1))#b 64 t 31
        self.inp_norm = nn.LayerNorm(20)
        self.inp_prelu = nn.PReLU(self.width)
        self.interction = interction(input_size = self.out_channels, normsize=20)
        #self.enc_dense1 = DenseBlock(20, 4, self.width) 
        #往下这一条是对特征进行卷积
        #self.enc_conv1 = nn.Conv2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1), stride=(1, 1))#b 64 t 31
        #elf.enc_norm1 = nn.LayerNorm(20)
        #self.enc_prelu1 = nn.PReLU(self.width)

    def forward(self, x1 ,x2):
        x = self.interction(x1,x2)
        out = self.inp_prelu(self.inp_norm(self.inp_conv(x)))  # [b, 64, T, 31]
        #out = self.enc_dense1(out)   # [b, 64, T, 31]
        #x = self.enc_prelu1(self.enc_norm1(self.enc_conv1(out)))  # [b, 64, T, 31]
        return out

class dense_encoder_mag(nn.Module):#入：b 64 t 31
    def __init__(self, width =64):
        super(dense_encoder_mag, self).__init__()
        self.in_channels = 64
        self.out_channels = 64
        self.width = width
        self.inp_conv = nn.Conv2d(in_channels=self.in_channels, out_channels=self.width, kernel_size=(1, 1))  # b，64,t,31
        self.inp_norm = nn.LayerNorm(20)#根据参数来决定在那个维度上运算
        self.inp_prelu = nn.PReLU(self.width)
        self.interction = interction(input_size = self.out_channels, normsize=20)
        #self.enc_dense1 = DenseBlock(20, 4, self.width) #b,64,t,31
        #可能要去掉
        #self.enc_conv1 = nn.Conv2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1), stride=(1, 1)) #b 64 t 31
        #self.enc_conv1对张量的最后两个维度进行卷积操作；
        #self.enc_norm1 = nn.LayerNorm(20)#还是按照维度量进行操作哪一个维度
        #self.enc_prelu1 = nn.PReLU(self.width)

    def forward(self, x1 ,x2):
        x = self.interction(x1,x2)
        out = self.inp_prelu(self.inp_norm(self.inp_conv(x)))  # [b, 64, T, 31]
        #out = self.enc_dense1(out)   # [b, 64, T, 31]
        #x = self.enc_prelu1(self.enc_norm1(self.enc_conv1(out)))  # [b, 64, T, 31]
        return out


class dense_decoder(nn.Module):
    def __init__(self, width =64):
        super(dense_decoder, self).__init__()
        self.in_channels = 1
        self.out_channels = 1
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), value=0.)
        self.pad1 = nn.ConstantPad2d((1, 0, 0, 0), value=0.)
        self.width =width
        self.dec_dense1 = DenseBlock(20, 4, self.width)
        #可能会去掉
        self.dec_conv1 = SPConvTranspose2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1), r=1)
        self.dec_norm1 = nn.LayerNorm(20)
        self.dec_prelu1 = nn.PReLU(self.width)

        self.out_conv = nn.Conv2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1))

    def forward(self, x):
        out = self.dec_dense1(x)
        out = self.dec_prelu1(self.dec_norm1(self.dec_conv1(x)))
        out = self.out_conv(out)#b c t f
        return out

class dense_decoder_masking(nn.Module):
    def __init__(self, width =64):
        super(dense_decoder_masking, self).__init__()
        self.in_channels = 1
        self.out_channels = 1
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), value=0.)
        self.pad1 = nn.ConstantPad2d((1, 0, 0, 0), value=0.)
        self.width =width
        self.dec_dense1 = DenseBlock(20, 4, self.width)
        self.dec_conv1 = SPConvTranspose2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1), r=1)
        self.dec_norm1 = nn.LayerNorm(20)
        self.dec_prelu1 = nn.PReLU(self.width)
        self.mask1 = nn.Sequential(
            nn.Conv2d(in_channels=self.width,out_channels=self.width, kernel_size= (1,1)),
            nn.Sigmoid()
        )
        self.mask2 = nn.Sequential(
            nn.Conv2d(in_channels=self.width,out_channels=self.width, kernel_size= (1,1)),
            nn.Tanh()
        )
        self.maskconv = nn.Conv2d(in_channels=self.width, out_channels=self.width, kernel_size=(1,1))
        #self.maskrelu = nn.ReLU(inplace=True)
        self.maskrelu = nn.Sigmoid()
        self.out_conv = nn.Conv2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1))

    def forward(self, x):#输入：#入：b 64 t 31
        out = self.dec_dense1(x)#b 64 t 31
        out = self.dec_prelu1(self.dec_norm1(self.dec_conv1(out)))
        out = self.out_conv(out)
        out = self.mask1(out) * self.mask2(out)
        out = self.maskrelu(self.maskconv(out))  # mask
        return out

class SPConvTranspose2d(nn.Module): #sub-pixel 
    #convolutionself.dec_conv1 = SPConvTranspose2d(in_channels=self.width, out_channels=self.width, kernel_size=(1, 1), r=2)
    def __init__(self, in_channels, out_channels, kernel_size, r=1):
        # upconvolution only along second dimension of image
        # Upsampling using sub pixel layers
        super(SPConvTranspose2d, self).__init__()
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels * r, kernel_size=kernel_size, stride=(1, 1))
        self.r = r

    def forward(self, x):
        out = self.conv(x)#B C*2 T F
        batch_size, nchannels, H, W = out.shape
        out = out.view((batch_size, self.r, nchannels // self.r, H, W))
        out = out.permute(0, 2, 3, 4, 1)#b c h w r 
        out = out.contiguous().view((batch_size, nchannels // self.r, H, -1))
        return out
    
class DenseBlock(nn.Module): #dilated dense block
    def __init__(self, input_size, depth=3, in_channels=64):#输入数据尺度/密集快的层数/通道数20
        super(DenseBlock, self).__init__()
        self.depth = depth
        self.in_channels = in_channels
        self.pad = nn.ConstantPad2d((1, 1, 1, 0), value=0.)#一个2维的常量填充层，用于在输入数据周围填充常数值0
        self.twidth = 2
        self.kernel_size = (self.twidth, 3)#卷积核大小(2,3)
        for i in range(self.depth):#对于密集块中的每一层，进行循环操作。
            dil = 2 ** i#膨胀率，随着层数而增加
            pad_length = self.twidth + (dil - 1) * (self.twidth - 1) - 1#dil=1,2,4,8
            #计算当前层的填充长度，用于保持卷积操作后特征图的大小不变。
            #1，2，4，8
            setattr(self, 'pad{}'.format(i + 1), nn.ConstantPad2d((1, 1, pad_length, 0), value=0.))
            #左右，顶底
            setattr(self, 'conv{}'.format(i + 1),#动态地为当前层添加卷积层。膨胀卷积
                    nn.Conv2d(self.in_channels * (i + 1), self.in_channels, kernel_size=self.kernel_size,
                              dilation=(dil, 1)))
            setattr(self, 'norm{}'.format(i + 1), nn.LayerNorm(input_size))#动态的为每一层加一个layernorm
            setattr(self, 'prelu{}'.format(i + 1), nn.PReLU(self.in_channels))#动态的为每一层加一个PReLU

    def forward(self, x):
        skip = x
        for i in range(self.depth):
            out = getattr(self, 'pad{}'.format(i + 1))(skip)
            out = getattr(self, 'conv{}'.format(i + 1))(out)
            out = getattr(self, 'norm{}'.format(i + 1))(out)
            out = getattr(self, 'prelu{}'.format(i + 1))(out)
            skip = torch.cat([out, skip], dim=1)
        return out

def _get_clones(module, N):
    return ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))

class interction(nn.Module):#中间的交互层
    def __init__(self, input_size, normsize):
        super(interction, self).__init__()
        self.inter = nn.Sequential(
            nn.Conv2d(2 * input_size, input_size, kernel_size=(1,1)),
            nn.LayerNorm(normsize),
            nn.Sigmoid()
        )
        #self.input_2d = nn.Conv2d(2*input_size, input_size, kernel_size=(1,1))
        #self.norm = LayerNorm(normsize)
        #self.sigmoid = nn.Sigmoid()

    def forward(self, input1, input2):
        input_merge = torch.cat((input1, input2), dim =1)
        output_mask = self.inter(input_merge)
        output = input1 + input2*output_mask
        return output

class interctiona(nn.Module):#中间的交互层
    def __init__(self, input_size, normsize):
        super(interctiona, self).__init__()
        self.inter = nn.Sequential(
            nn.Conv2d(2 * input_size, input_size, kernel_size=(1,1)),
            nn.LayerNorm(normsize),
            nn.Sigmoid()
        )
        #self.input_2d = nn.Conv2d(2*input_size, input_size, kernel_size=(1,1))
        #self.norm = LayerNorm(normsize)
        #self.sigmoid = nn.Sigmoid()

    def forward(self, input1, input2):
        input_merge = torch.cat((input1, input2), dim =1)
        output_mask = self.inter(input_merge)
        output = input1 + input2
        output = output*output_mask
        return output

class MaskDecoder(nn.Module):
    def __init__(self, channels=64):#在对其进行掩码
        super(MaskDecoder, self).__init__()
        self.band = torch.Tensor([
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,   17])
        for i in range(len(self.band)):
            setattr(self, 'norm{}'.format(i + 1), nn.LayerNorm(channels))
            setattr(self, 'fc1{}'.format(i + 1), nn.Linear(channels,4*channels))#输入——>输出
            setattr(self, 'tanh{}'.format(i + 1), nn.Tanh())
            setattr(self, 'fc2{}'.format(i + 1), nn.Linear(4*channels,int(self.band[i]*4)))
            setattr(self, 'glu{}'.format(i + 1), nn.GLU())

    def forward(self, x):#传入x（B,N,T,K）
        #print (x.shape)
        for i in range(len(self.band)):
            x_band = x[:,:,:,i]#从输入张量x中选择第i个频带的数据。
            #print (x_band.shape)
            x_band = x_band.transpose(1,2)
            out = getattr(self, 'norm{}'.format(i + 1))(x_band)
            out = out.transpose(1,2)
            #print (out.shape)
            out = getattr(self, 'fc1{}'.format(i + 1))(out.transpose(1,2))
            #print (out.shape)
            out = getattr(self, 'tanh{}'.format(i + 1))(out)
            out = getattr(self, 'fc2{}'.format(i + 1))(out)#bt24
            #print (out.shape)
            out = getattr(self, 'glu{}'.format(i + 1))(out)
            #print (out.shape)
            #b f t 
            out = torch.reshape(out,[out.size(0),out.size(1),int(out.size(2)/2),2])#b tf 2
            #print (out.shape)
            if i == 0:
                m = out
            else:
                m = torch.cat((m,out),dim=2)#b t f  -1 2
        #print (m.shape)
        return m.transpose(1,2)

class MaskDecoder_meg(nn.Module):
    def __init__(self, channels=64):#在对其进行掩码
        super(MaskDecoder_meg, self).__init__()
        self.band = torch.Tensor([
        2,    3,    3,    3,    3,   3,   3,       
        8,    8,    8,    8,    8,   8,   8,    8,      
        12,   16,   16,   16,   17])
        for i in range(len(self.band)):
            setattr(self, 'norm{}'.format(i + 1), nn.LayerNorm(channels))
            setattr(self, 'fc1{}'.format(i + 1), nn.Linear(channels,4*channels))#输入——>输出
            setattr(self, 'tanh{}'.format(i + 1), nn.Tanh())
            setattr(self, 'fc2{}'.format(i + 1), nn.Linear(4*channels,int(self.band[i]*2)))
            setattr(self, 'glu{}'.format(i + 1), nn.GLU())

    def forward(self, x):#传入x（B,N,T,K）
        print (x.shape)
        for i in range(len(self.band)):
            x_band = x[:,:,:,i]#从输入张量x中选择第i个频带的数据。
            print (x_band.shape)
            x_band = x_band.transpose(1,3)
            
            out = getattr(self, 'norm{}'.format(i + 1))(x_band)
            out = out.transpose(1,3)
            print (out.shape)
            out = getattr(self, 'fc1{}'.format(i + 1))(out.transpose(1,2))
            print (out.shape)
            out = getattr(self, 'tanh{}'.format(i + 1))(out)
            out = getattr(self, 'fc2{}'.format(i + 1))(out)#bt24
            #print (out.shape)
            out = getattr(self, 'glu{}'.format(i + 1))(out)
            #print (out.shape)
            #b f t 
            out = torch.reshape(out,[out.size(0),out.size(1),int(out.size(2))])#b tf 2
            #print (out.shape)
            if i == 0:
                m = out
            else:
                m = torch.cat((m,out),dim=2)#b t f  -1 2
        #print (m.shape)
        return m.transpose(1,2)
        
class Discriminator(nn.Module):#条件生成对抗网络
    def __init__(self, ndf, in_channel=2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_channel, ndf, (4,4), (2,2), (1,1), bias=False)),
            nn.InstanceNorm2d(ndf, affine=True),#进行了实例归一化
            nn.PReLU(ndf),
            nn.utils.spectral_norm(nn.Conv2d(ndf, ndf*2, (4,4), (2,2), (1,1), bias=False)),
            nn.InstanceNorm2d(ndf*2, affine=True),#输入通道为ndf，输出通道为ndf*2
            nn.PReLU(2*ndf),
            nn.utils.spectral_norm(nn.Conv2d(ndf*2, ndf*4, (4,4), (2,2), (1,1), bias=False)),
            nn.InstanceNorm2d(ndf*4, affine=True),
            nn.PReLU(4*ndf),
            nn.utils.spectral_norm(nn.Conv2d(ndf*4, ndf*8, (4,4), (2,2), (1,1), bias=False)),
            nn.InstanceNorm2d(ndf*8, affine=True),
            nn.PReLU(8*ndf),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.utils.spectral_norm(nn.Linear(ndf*8, ndf*4)),
            nn.Dropout(0.3),
            nn.PReLU(4*ndf),
            nn.utils.spectral_norm(nn.Linear(ndf*4, 1)),
            LearnableSigmoid(1)
        )

    def forward(self, x, y):
        xy = torch.cat([x, y], dim=1)
        return self.layers(xy)





class LayerNormalization4D(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        param_size = [1, input_dimension, 1, 1]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)#可学习参数
        init.zeros_(self.beta)#可学习参数
        self.eps = eps

    def forward(self, x):
        if x.ndim == 4:
            _, C, _, _ = x.shape
            stat_dim = (1,)
        else:
            raise ValueError("Expect x to have 4 dimensions, but got {}".format(x.ndim))
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,1,T,F]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,1,T,F]
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat