import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights, resnet50, ResNet50_Weights, resnet34, ResNet34_Weights


def reconstruction_kld(recon, target, kl_values, beta=1.0):
    
    recon_loss = F.mse_loss(recon, target)
    kl_weights = [0.4, 0.3, 0.2, 0.1]

    kl_loss = 0.0
    for kl, w in zip(kl_values, kl_weights):
        kl_loss += w * kl

    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss
    

def kl_gaussian(mu_q, logvar_q, mu_p, logvar_p):
    kl = 0.5 * (
        logvar_p - logvar_q +
        (torch.exp(logvar_q) + (mu_q - mu_p)**2) / torch.exp(logvar_p)
        - 1
    )

    # Sum over latent dimension (dim=1)
    kl = kl.sum(dim=1)
    
    return kl.mean()     


class ResNetTokenizer(nn.Module):
    def __init__(self, img_size=128, hidden_dim=64, pretrained=True):
        super().__init__()

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.feat_dim = 2048
        self.hidden_dim = hidden_dim
        self.tokens_h = img_size // 32
        self.tokens_w = img_size // 32
        self.num_tokens = self.tokens_h * self.tokens_w  # e.g., 4 x 4 = 16

        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, hidden_dim))
        self.proj = nn.Linear(self.feat_dim, hidden_dim)

    def forward(self, x):
        B = x.size(0)

        feats = self.backbone(x)  # (B, 512, H', W')
        B, C, Hf, Wf = feats.shape  
        tokens = feats.permute(0, 2, 3, 1).reshape(B, Hf * Wf, C)
        tokens = self.proj(tokens) + self.pos_embed

        return tokens


class CamerasEncoder(nn.Module):
    def __init__(self, img_size=128, hidden_dim=64, num_cameras=3):
        super().__init__()
        self.num_cameras=num_cameras
        self.resnet_tokenizer = ResNetTokenizer(img_size=img_size, hidden_dim=hidden_dim, pretrained=True)
        self.fuse_att = TransformerBlock(hidden_dim)
        self.camera_embed = nn.Parameter(torch.randn(1, self.num_cameras, hidden_dim))
    
    def forward(self, images):
        tokens = []

        for c in range(self.num_cameras):
            camera = images[:, c]          # (B, C, H, W)
            camera_tokens = self.resnet_tokenizer(camera)  # (B, N, D)
            tokens.append(camera_tokens)

        tokens = torch.stack(tokens, dim=1)     # (B, num_cameras, N, D)
        tokens = tokens + self.camera_embed[:, :, None, :]
        tokens = tokens.flatten(1, 2)           # (B, num_cameras*N, D)
        tokens = self.fuse_att(q=tokens, k=tokens, v=tokens)

        return tokens


class VectorTokenizer(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, seq_len=8):
        super().__init__()
        self.seq_len=seq_len
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  
            nn.ReLU()
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.seq_len, hidden_dim))
        
    def forward(self, x):
        x = self.mlp(x)                             # (B, L, hidden_dim)
        x = x + self.pos_embed
        return x                                    # (B, L, hidden_dim)


class IntentionTokenizer(nn.Module):
    def __init__(self, hidden_dim=64, seq_len=8):
        super().__init__()

        self.intent_to_id = {
            "GO_STRAIGHT": 0,
            "GO_LEFT": 1,
            "GO_RIGHT": 2,
        }

        self.embedding = nn.Embedding(len(self.intent_to_id), hidden_dim)
        
    def forward(self, x):
        ids = torch.tensor(
            [self.intent_to_id[intent] for intent in x], 
            dtype=torch.long, 
            device=self.embedding.weight.device
            )

        return self.embedding(ids)                  # (B, D)                  


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, q, k, v):
        q_in = q
        q = self.norm_q(q)
        k = self.norm_kv(k)
        v = self.norm_kv(v)
        h, _ = self.attn(q, k, v)
        x = q_in + h
        h = self.mlp(self.norm2(x))
        x = x + h

        return x
    

class Head(nn.Module):
    def __init__(self, hidden_dim, latent_dim):
        super().__init__()
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        # x: (B, seq_len, hidden_dim)
        x_pooled = x.mean(dim=1)  # (B, hidden_dim)
        mu = self.mu(x_pooled)          # (B, latent_dim)
        logvar = self.logvar(x_pooled)  # (B, latent_dim)
        logvar = torch.clamp(logvar, -10, 10)
        return mu, logvar


class LatentProjection(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, seq_len=8):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, seq_len),  
            nn.ReLU()
        )
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),  
            nn.ReLU()
        )
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, hidden_dim))
        
    def forward(self, x):
        x = self.proj(x)        # (B, seq_len)
        x = x.unsqueeze(-1)     # (B, seq_len, 1)
        x = self.mlp(x)         # (B, seq_len, hidden_dim)
        x = x + self.pos_embed
        return x


class EncoderLevel(nn.Module):
    def __init__(self, hidden_dim_in, hidden_dim_out):
        super().__init__()
        self.gamma = nn.Linear(hidden_dim_in, hidden_dim_in)
        self.beta = nn.Linear(hidden_dim_in, hidden_dim_in)

        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

        self.attn_c = TransformerBlock(hidden_dim_in) 
        self.proj = nn.Linear(hidden_dim_in, hidden_dim_out)

    def forward(self, x, c, i):
        gamma = self.gamma(i).unsqueeze(1)  # (B, 1, D)
        beta = self.beta(i).unsqueeze(1)    # (B, 1, D)

        h = gamma * x + beta
        h = self.attn_c(q=h, k=c, v=c)
        h = self.proj(h)
        return h


class FinalHead(nn.Module):
    def __init__(self, hidden_dim, output_dim, seq_len, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.01)
        self.attn_pool = nn.MultiheadAttention(embed_dim=hidden_dim, 
                                               num_heads=num_heads, 
                                               batch_first=True)
        self.proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        B, L, H = x.shape
        query = self.query.expand(B, -1, -1)                       # (B, 1, H)
        attn_out, _ = self.attn_pool(query=query, key=x, value=x)  # (B, 1, H)
        pooled = attn_out.squeeze(1)                               # (B, H)
        out = self.proj(pooled)                                    # (B, output_dim)
        return out


class DecoderLevel(nn.Module):
    def __init__(self, hidden_dim_in, hidden_dim_out, seq_len, output_dim=3):
        super().__init__()
        self.gamma = nn.Linear(hidden_dim_in, hidden_dim_in)
        self.beta = nn.Linear(hidden_dim_in, hidden_dim_in)

        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

        self.attn_c = TransformerBlock(hidden_dim_in) 
        self.proj = nn.Linear(hidden_dim_in, hidden_dim_out)
        self.final_head = FinalHead(hidden_dim_out, output_dim, seq_len)

    def forward(self, x, c, i):
        gamma = self.gamma(i).unsqueeze(1)  
        beta = self.beta(i).unsqueeze(1)    

        h = gamma * x + beta
        h = self.attn_c(q=h, k=c, v=c)
        h = self.proj(h)
        out = self.final_head(h)
        return out


class CVAE(nn.Module):
    def __init__(self, hidden_dim=32, input_dim=3, input_len=60, num_cameras=3,  img_size=256, latent_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.patch_size = 16
        self.seq_len    = input_len
        
        # Conditioning image tokenizer
        self.cameras_encoder = CamerasEncoder(img_size=img_size, hidden_dim=hidden_dim, num_cameras=num_cameras)

        # Conditioning intention tokenizer
        self.intention_tokenizer = IntentionTokenizer(hidden_dim=hidden_dim)

        # Input tokenizer
        self.input_tokenizer = VectorTokenizer(input_dim=input_dim, hidden_dim=hidden_dim, seq_len=self.seq_len)

        # Encoder
        self.enc = EncoderLevel(hidden_dim, hidden_dim)      

        # Posterior head
        self.pos = Head(hidden_dim, latent_dim)    

        # Latent Projection
        self.lat = LatentProjection(input_dim=latent_dim, hidden_dim=hidden_dim, seq_len=self.seq_len)

        # Decoder    
        self.dec =  DecoderLevel(hidden_dim, hidden_dim, output_dim=input_dim, seq_len=self.seq_len)    

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, c, i):
        c = self.cameras_encoder(c)
        i = self.intention_tokenizer(i)
        x = self.input_tokenizer(x)

        h = self.enc(x, c, i)
        
        mu, logvar = self.pos(h)
        z = self.reparameterize(mu, logvar)
        q = self.lat(z)
        out = self.dec(q, c, i)
        
        kl = kl_gaussian(mu, logvar, torch.zeros_like(mu), torch.zeros_like(logvar))
        
        return out, [kl, kl, kl, kl]

    #@torch.no_grad()
    def generate(self, c, i, batch=1, device="cpu"):
        c = c.to(device).expand(batch, -1, -1, -1, -1)
        
        c = self.cameras_encoder(c)
        i = self.intention_tokenizer(i)
        mu = torch.zeros(self.latent_dim).to(device)
        logvar = torch.zeros(self.latent_dim).to(device)
        z = self.reparameterize(mu, logvar) 
        q = self.lat(z)
        out = self.dec(q, c, i)

        return out


if __name__ == "__main__":
    import sys
    from torch.utils.data import DataLoader
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from dataset import DatasetE2E

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    batch_size = 4
    img_size = 256
    traj_len = 20
    history = 3
    model = CVAE(hidden_dim=32, input_dim=2, input_len=traj_len, img_size=img_size, latent_dim=64, num_cameras=8).to(device)

    root_dir = "../../../../mnt/nfs-share/AI_Datasets/_unzipped/waymoE2E"
    '''
    dataset = DatasetE2E(
        root_dir=root_dir,
        split="val",
        future_traj_points=20,
        past_traj_points=20,
    )

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False,  num_workers=4, pin_memory=True)
    
    sample = next(iter(dataloader))
    '''
    model.eval()
    with torch.no_grad():
        '''
        trajectory = sample["future_trajectory"].to(device)
        img = sample["images"].to(device)
        intent = sample["intent"]
        '''
        trajectory = torch.randn(batch_size, 20, 2).to(device)
        img = torch.randn(batch_size, 8, 3, 256, 256).to(device)
        intent = ["GO_STRAIGHT"] * batch_size

        print("\ntrajectory shape:", trajectory.shape)
        print("intent:", intent)
        print("images shape:", img.shape)

        output, kl = model(trajectory, img, intent)
        output = model.generate(img, intent, batch=batch_size, device=device)

        print("\nreconstructed output:", output.shape)
        print("generated output:", output.shape)