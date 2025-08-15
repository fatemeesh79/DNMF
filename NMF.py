import torch

class NMF:
    def __init__(
        self,
        rank: int,
        n_iter: int = 200,
        tol: float = 1e-4,
        init_mode: str = 'nndsvd',
        random_state: int | None = None,
        device: torch.device | None = None
    ):
        
        self.rank = rank
        self.n_iter = n_iter
        self.tol = tol
        self.init_mode = init_mode
        self.random_state = random_state
        self.device = device

    def _random_init(self, A: torch.Tensor):
        m, n = A.shape
        device, dtype = A.device, A.dtype
        gen = torch.Generator(device=device)
        if self.random_state is not None:
            gen.manual_seed(self.random_state)
        W = torch.rand((m, self.rank), device=device, dtype=dtype, generator=gen)
        H = torch.rand((self.rank, n), device=device, dtype=dtype, generator=gen)
        return W, H

    def _nndsvd_init(self, A: torch.Tensor):
        m, n = A.shape
        assert 1 <= self.rank <= min(m, n), "rank must be between 1 and min(m,n)"
        device, dtype = A.device, A.dtype
        # truncated SVD
        U, S, Vh = torch.linalg.svd(A.to(dtype), full_matrices=False)
        V = Vh.transpose(0, 1)

        W = torch.zeros((m, self.rank), device=device, dtype=dtype)
        H = torch.zeros((self.rank, n), device=device, dtype=dtype)

        # first component
        W[:, 0] = torch.sqrt(S[0]) * torch.abs(U[:, 0])
        H[0, :] = torch.sqrt(S[0]) * torch.abs(V[:, 0])

        # remaining
        for i in range(1, self.rank):
            u_i, v_i = U[:, i], V[:, i]
            u_pos = torch.clamp(u_i, min=0);  u_neg = torch.clamp(-u_i, min=0)
            v_pos = torch.clamp(v_i, min=0);  v_neg = torch.clamp(-v_i, min=0)

            u_pos_n = torch.norm(u_pos, p=2)
            u_neg_n = torch.norm(u_neg, p=2)
            v_pos_n = torch.norm(v_pos, p=2)
            v_neg_n = torch.norm(v_neg, p=2)

            pos_score = u_pos_n * v_pos_n
            neg_score = u_neg_n * v_neg_n

            if pos_score >= neg_score:
                factor = torch.sqrt(S[i] * pos_score)
                if u_pos_n > 0 and v_pos_n > 0:
                    W[:, i] = (factor / u_pos_n) * u_pos
                    H[i, :] = (factor / v_pos_n) * v_pos
            else:
                factor = torch.sqrt(S[i] * neg_score)
                if u_neg_n > 0 and v_neg_n > 0:
                    W[:, i] = (factor / u_neg_n) * u_neg
                    H[i, :] = (factor / v_neg_n) * v_neg

        return W, H

    def fit(self, V: torch.Tensor):
  
        device = self.device or V.device
        V = V.to(device=device, dtype=torch.float32)

        # initialize
        if self.init_mode == 'random':
            W, H = self._random_init(V)
        elif self.init_mode == 'nndsvd':
            W, H = self._nndsvd_init(V)
        else:
            raise ValueError(f"Unknown init_mode '{self.init_mode}'")

        eps = torch.finfo(V.dtype).eps
        errors: list[float] = []

        for i in range(self.n_iter):
            # update H
            H *= (W.T @ V) / ((W.T @ W) @ H + eps)
            # update W
            W *= (V @ H.T) / (W @ (H @ H.T) + eps)

            # error
            V_hat = W @ H
            err = torch.norm(V - V_hat, p='fro').item()
            errors.append(err)

            if i > 0 and abs(errors[-2] - err) < self.tol:
                break

        return W, H, errors

    def fit_transform(self, V: torch.Tensor):

        W, H, _ = self.fit(V)
        return W, H

