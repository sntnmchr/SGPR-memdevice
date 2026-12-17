import pyro.contrib.gp as gp

import torch
import torch.distributions as torchdist
from torch.distributions import constraints

import pyro
import pyro.distributions as dist
from pyro.contrib.gp.models.model import GPModel

from pyro.nn.module import PyroParam, pyro_method
from pyro.util import warn_if_nan


class GPRegression(gp.models.GPRegression):
    def __init__(self, X, y, kernel, noise=None, mean_function=None, jitter=1e-6):
        gp.models.GPModel.__init__(self, X, y, kernel, mean_function, jitter)

        noise = self.X.new_tensor(1.0) if noise is None else noise
        self.noise = PyroParam(noise, constraints.positive)

        # For forward
        self.tmp2_cached = None
        self.Lff_cashed = None

    def cache_preds(self):
        self.set_mode("guide")

        N = self.X.size(0)
        Kff = self.kernel(self.X).contiguous()
        Kff.view(-1)[:: N + 1] += self.jitter + self.noise  # add noise to the diagonal
        Lff = torch.linalg.cholesky(Kff)

        y_residual = self.y - self.mean_function(self.X)

        f_loc = y_residual

        latent_shape = f_loc.shape[:-1]

        # convert f_loc_shape from latent_shape x N to N x latent_shape
        f_loc = f_loc.permute(-1, *range(len(latent_shape)))
        # convert f_loc to 2D tensor for packing
        f_loc_2D = f_loc.reshape(N, -1)

        # loc = Kf*.T @ inv(Lff).T @ inv(Lff) @ f_loc
        # loc = Kf*.T @ inv(Lff).T @ v
        v = f_loc_2D.triangular_solve(Lff, upper=False)[0]
        # loc = Kf*.T @ temp2
        tmp2 = v.triangular_solve(Lff.t(), upper=True)[0]

        self.tmp2_cached = tmp2  # W_vec

        self.Lff_cashed = Lff

    def forward(self, Xnew, full_cov=False, noiseless=True):
        # p(f* | Xnew, X, kernel, f_loc, f_scale_tril) ~ N(f* | loc, cov)
        # Kff = Lff @ Lff.T
        # v = inv(Lff) @ f_loc  <- whitened f_loc
        # Denote:
        #     W = (inv(Lff) @ Kf*).T
        # loc = K*f @ inv(Kff) @ f_loc = W @ v

        # loc = (inv(Lff) @ Kf*).T @ inv(Lff) @ f_loc
        # loc = Kf*.T @ inv(Lff).T @ inv(Lff) @ f_loc
        # loc = Kf*.T @ inv(Lff).T @ v
        # loc = Kf*.T @ temp2

        self._check_Xnew_shape(Xnew)
        self.set_mode("guide")

        if self.tmp2_cached is None:
            self.cache_preds()

        tmp2 = self.tmp2_cached  # W_vec

        Kfs = self.kernel(self.X, Xnew)

        f_loc = self.y - self.mean_function(self.X)

        latent_shape = f_loc.shape[:-1]

        M = Xnew.size(0)
        loc_shape = latent_shape + (M,)
        loc = Kfs.t().matmul(tmp2).reshape(loc_shape)

        # varの計算
        Lff = self.Lff_cashed
        W = Kfs.triangular_solve(Lff, upper=False)[0].t()

        Kssdiag = self.kernel(Xnew, diag=True)
        Qssdiag = W.pow(2).sum(dim=-1)
        # Theoretically, Kss - Qss is non-negative; but due to numerical
        # computation, that might not be the case in practice.
        var = (Kssdiag - Qssdiag).clamp(min=0)

        var = var.expand(latent_shape + (M,))

        return loc + self.mean_function(Xnew), var
