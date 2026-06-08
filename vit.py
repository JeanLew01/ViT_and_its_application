import torch
import torch.nn as nn
from functools import partial
from collections import OrderedDict

# drop path is used to increase the generalization ability

def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training: # if drop probability is 0 or not in training mode, return input x without dropping
        return x
    keep_prob = 1 - drop_prob # calculate keep probability
    shape = (x.shape[0],) + (1,) * (x.ndim - 1) # shape for broadcasting, keep batch dimension and add singleton dimensions for the rest
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device) # generate random tensor with values in [0, 1) and add keep probability to it, shape is (B, 1, 1, 1) for broadcasting
    random_tensor.floor_() # floor the random tensor to get binary mask, values are 0 or 1
    output = x.div(keep_prob) * random_tensor # scale the input x by dividing by keep probability to maintain expected value, and multiply by random tensor to drop paths
    return output 

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training) # apply drop path to input x with specified drop probability and training mode
    

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768,norm_layer=None):
        # img size: input image size; patch size: size of each patch; in channels: number of input channels;
        super().__init__()
        img_size = (img_size, img_size) # ensure img size is a tuple
        patch_size = (patch_size, patch_size) # ensure patch size is a tuple
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1]) # number of patches in height and width 224//16 = 14, 224//16 = 14
        self.num_patches = self.grid_size[0] * self.grid_size[1] # 14 * 14 = 196 number of patches

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size) # (3, 224, 224) -> (768, 14, 14)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity() # normalization layer

    def forward(self, x):
        B, C, H, W = x.shape # shape of input image (B, 3, 224, 224)
        assert H == self.img_size[0] and W == self.img_size[1], f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2) # (B, 768, 14, 14) -> (B, 768, 196) -> (B, 196, 768)
        x = self.norm(x) # apply normalization
        return x
    
class Attention(nn.Module):
    def __init__(self,
                 dim = 768, #input token size 
                 num_heads = 8, #number of attention heads
                 qkv_bias = False, #whether to add bias to qkv projections
                 qk_scale = None, # scaling factor for qk, when None, default to sqrt(head_dim)
                 atte_frop_ration = 0., #rate of dropout for attention probabilities, avoid overfitting
                 proj_drop = 0., #rate of dropout for output projection, avoid overfitting
                 ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads # dimension of each head
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias) # linear layer to project input to q, k, v
        self.att_drop = nn.Dropout(atte_frop_ration) # dropout layer for attention probabilities
        self.proj_drop = nn.Dropout(proj_drop) # dropout layer for output projection
        self.proj = nn.Linear(dim, dim) # linear layer for output projection
        # concat each heads and project back to original dimension
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, N, C = x.shape # shape of input tokens (B, 196, 768)
        # B N 3*C -> B N 3 num_heads head_dim -> 3 B num_heads N head_dim
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4) # (B, 196, 768*3) -> (B, 196, 3, 8, 96) -> (3, B, 8, 196, 96)
        q,k,v = qkv[0], qkv[1], qkv[2] # split qkv into q, k, v (B, 8, 196, 96)
        attn = (q @ k.transpose(-2, -1)) * self.scale # calculate attention scores (B, 8, 196, 96) @ (B, 8, 96, 196) -> (B, 8, 196, 196)
        attn = attn.softmax(dim=-1) # apply softmax to get attention probabilities
        attn = self.att_drop(attn) # apply dropout to attention probabilities
        x = (attn @ v).transpose(1, 2).reshape(B, N, C) # (B, 8, 196, 196) @ (B, 8, 196, 96) -> (B, 8, 196, 96) -> (B, 196, 768)
        x = self.proj(x)
        x = self.proj_drop(x) # apply dropout to output projection

        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        # in_features: input feature dimension; hidden_features: hidden layer dimension = 4*in_features; out_features: output feature dimension = in_features;
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features) # linear layer for hidden layer
        self.act = act_layer() # activation function
        self.fc2 = nn.Linear(hidden_features, out_features) # linear layer for output layer
        self.drop = nn.Dropout(drop) # dropout layer for output

    def forward(self, x):
        x = self.fc1(x) # (B, 196, 768) -> (B, 196, 3072)
        x = self.act(x) # apply activation function
        x = self.drop(x) # apply neurons randomly
        x = self.fc2(x) # (B, 196, 3072) -> (B, 196, 768)
        x = self.drop(x) # apply dropout to output
        return x

class Block(nn.Module):
    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qkv_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU, 
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim) # layer normalization before attention
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qkv_scale, atte_frop_ration=attn_drop, proj_drop=drop) # attention layer
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity() # drop path layer for stochastic depth
        self.norm2 = norm_layer(dim) # layer normalization before MLP
        mlp_hidden_dim = int(dim * mlp_ratio) # hidden dimension for MLP
        # define MLP hidden Layer, transfer dim = dim_hidden_dim
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop) # MLP layer

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x))) # apply attention and add residual connection
        x = x + self.drop_path(self.mlp(self.norm2(x))) # apply MLP and add residual connection
        return x
    
class VisionTransformer(nn.Module):
    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 in_channels=3,
                 num_classes=1000,
                 embed_dim=768,
                 depth=12,
                 num_heads=8,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 qkv_scale=None,
                 representation_size=None,
                 distilled = False,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 emb_layer=PatchEmbedding,
                 norm_layer=nn.LayerNorm,
                 act_layer=None):
        super(VisionTransformer,self).__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim # feature dimension for classification head
        self.num_tokens = 2 if distilled else 1
        
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6) # default normalization layer
        act_layer = act_layer or nn.GELU # default activation function
        

        self.patch_embed = emb_layer(img_size=img_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim, norm_layer=norm_layer) # patch embedding layer
        num_patches = self.patch_embed.num_patches # number of patches 196
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) # class token for classification, shape (1, 1, 768)
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None # distillation token for distillation training, shape (1, 1, 768) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim)) # positional embedding for patches and class token, shape (1, 197, 768), same after concatenating
        self.pos_drop = nn.Dropout(p=drop_rate) # dropout layer for positional embedding
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)] # stochastic depth decay rule for drop path rates across blocks
        # using NN.sequential to stack transformer blocks, depth corresponding to L in the system
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qkv_scale=qkv_scale, 
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer) for i in range(depth)
                  ]) # list of transformer blocks
        self.norm = norm_layer(embed_dim) # layer normalization before classification head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity() # classification head

        if representation_size and not distilled:
            self.has_logits = True
            self.num_features = representation_size
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(embed_dim, representation_size)),
                ('act', nn.Tanh())])        
            ) # linear layer for pre-logits representation
        else:
            self.has_logits = False
            self.pre_logits = nn.Identity() # identity layer for pre-logits representation

        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity() # classification head
        self.head_dist = None
        if distilled:
            self.head_dist = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity() # distillation head for distillation training
        
        # parameter initialization
        nn.init.trunc_normal_(self.pos_embed, std=0.02) # initialize
        if self.dist_token is not None:
            nn.init.trunc_normal_(self.dist_token, std=0.02) # initialize distillation token
        nn.init.trunc_normal_(self.cls_token, std=0.02) # initialize class token
        self.apply(self._init_weights) # apply weight initialization to all modules

    def forward_features(self, x):
        B = x.shape[0] # batch size
        x = self.patch_embed(x) # (B, 3, 224, 224) -> (B, 196, 768)
        cls_tokens = self.cls_token.expand(B, -1, -1) # expand class token to batch size (B, 1, 768)
        
        if self.dist_token is not None:
            dist_tokens = self.dist_token.expand(B, -1, -1) # expand distillation token to batch size (B, 1, 768)
            x = torch.cat((cls_tokens, dist_tokens, x), dim=1) # concatenate class token, distillation token and patch embeddings (B, 198, 768)
        else:
            x = torch.cat((cls_tokens, x), dim=1) # concatenate class token and patch embeddings (B, 197, 768)
        
        x = x + self.pos_embed # add positional embedding to tokens
        x = self.pos_drop(x) # apply dropout to tokens
        x = self.blocks(x) # pass tokens through transformer blocks
        x = self.norm(x) # apply layer normalization to output of transformer blocks
        return x[:, 0] if self.dist_token is None else (x[:, 0], x[:, 1]) # return class token output for classification head and distillation token output for distillation head if distilled


    def forward(self,x):
        x = self.forward_features(x) # get features from transformer blocks
        if self.head_dist is not None:
            x, x_dist = self.head(x[0]), self.head_dist(x[1])
            if self.training and not torch.jit.is_scripting():
                return x, x_dist
            return (x + x_dist) / 2
        else:
            x = self.pre_logits(x)
            x = self.head(x)
        return x
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02) # initialize linear layer weights
            if m.bias is not None: # if linear layer has bias, initialize it to zero
                nn.init.zeros_(m.bias) # initialize linear layer biases to zero
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') # initialize convolutional layer weights
            if m.bias is not None:
                nn.init.zeros_(m.bias) # initialize convolutional layer biases to zero
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias) # initialize layer normalization biases to zero
            nn.init.ones_(m.weight) # initialize layer normalization weights to one
    
def vit_base_patch16_224(num_classes:int=1000, **kwargs):
    model = VisionTransformer(img_size=224,
                              patch_size=16,
                              embed_dim=768,
                              depth=12,
                              num_heads=8,
                              mlp_ratio=4,
                              qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6),
                              num_classes=num_classes, **kwargs)
    return model
