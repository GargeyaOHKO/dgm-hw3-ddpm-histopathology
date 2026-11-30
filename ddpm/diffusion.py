import torch
import torch.nn.functional as F


class GaussianDiffusion:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cuda"):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        f = lambda x: x.float().to(device)
        self.betas = f(betas)
        self.alphas_cumprod = f(abar)
        self.sqrt_abar = f(abar.sqrt())
        self.sqrt_1m_abar = f((1 - abar).sqrt())
        self.sqrt_recip_alpha = f(alphas.rsqrt())
        self.eps_coef = f(betas / (1 - abar).sqrt())
        self.post_var = f(betas * (1 - abar_prev) / (1 - abar))
        self.abar64 = abar.to(device)

    @staticmethod
    def _bc(v, t):
        return v[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self._bc(self.sqrt_abar, t) * x0 + self._bc(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t)
        return F.mse_loss(pred.float(), noise)

    @torch.no_grad()
    def ddpm_sample(self, model, shape, device="cuda"):
        x = torch.randn(shape, device=device)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t).float()
            mean = self._bc(self.sqrt_recip_alpha, t) * (x - self._bc(self.eps_coef, t) * eps)
            if i > 0:
                x = mean + self._bc(self.betas, t).sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim_sample(self, model, shape, steps=100, eta=0.0, device="cuda"):
        ts = torch.linspace(self.T - 1, 0, steps, device=device).round().long()
        x = torch.randn(shape, device=device)
        for j, i in enumerate(ts):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            eps = model(x, t).float()
            a_t = self.alphas_cumprod[i]
            a_prev = self.alphas_cumprod[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0, device=device)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and j + 1 < len(ts):
                x = x + sigma * torch.randn_like(x)
        return x.clamp(-1, 1)
