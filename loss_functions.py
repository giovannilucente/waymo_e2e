import torch
import math
import torch.nn.functional as F
import math

class BetaAnnealer:
    def __init__(self, beta_start=0.0, beta_end=1.0, n_steps=10000, schedule='linear'):
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.n_steps = n_steps
        self.schedule = schedule
        self.step_count = 0

    def step(self):
        """Compute beta value for current step and increment counter."""
        progress = min(self.step_count / self.n_steps, 1.0)
        
        if self.schedule == 'linear':
            beta = self.linear_schedule(progress)
        elif self.schedule == 'cosine':
            beta = self.cosine_schedule(progress)
        elif self.schedule == 'sigmoid':
            beta = self.sigmoid_schedule(progress)
        else:
            raise ValueError("Invalid schedule type. Choose from 'linear', 'cosine', 'sigmoid'.")
        
        self.step_count += 1
        return beta
    
    def linear_schedule(self, progress):
        return self.beta_start + progress * (self.beta_end - self.beta_start)
    
    def cosine_schedule(self, progress):
        cosine_progress = (1 - math.cos(progress * math.pi)) / 2
        return self.beta_start + cosine_progress * (self.beta_end - self.beta_start)
    
    def sigmoid_schedule(self, progress):
        x = (progress - 0.5) * 12
        sigmoid_progress = 1 / (1 + math.exp(-x))
        return self.beta_start + sigmoid_progress * (self.beta_end - self.beta_start)
        

def reconstruction_kld(recon, target, kl_values, beta=1.0):
    
    recon_loss = F.mse_loss(recon, target)
    kl_weights = [0.4, 0.3, 0.2, 0.1]

    kl_loss = 0.0
    for kl, w in zip(kl_values, kl_weights):
        kl_loss += w * kl

    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss


def compute_ADE(pred, target, scale=10.0):
    pred = pred
    target = target

    pred = torch.cumsum(pred, dim=1) * scale
    target = torch.cumsum(target, dim=1) * scale

    error = torch.norm(pred - target, dim=-1)  # (B,T)
    return error.mean()
