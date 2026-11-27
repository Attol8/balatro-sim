"""Python side of docs/contracts/env-abi.md: buffers and torch views over them."""

import numpy as np
import torch


def buffer_shapes(spec: dict, n: int) -> dict:
    T, F, A = spec["n_tokens"], spec["feat_dim"], spec["n_action_types"]
    TP, FP = spec["n_priv_tokens"], spec["priv_feat_dim"]
    shapes = {
        "types": ((n, T), torch.int32),
        "feats": ((n, T, F), torch.float32),
        "type_mask": ((n, A), torch.bool),
        "ptr_mask": ((n, A, T), torch.bool),
        "priv_types": ((n, TP), torch.int32),
        "priv_feats": ((n, TP, FP), torch.float32),
        "actions": ((n, 2), torch.int32),
        "rewards": ((n,), torch.float32),
        "terminals": ((n,), torch.bool),
        "truncations": ((n,), torch.bool),
        "discounts": ((n,), torch.float32),
    }
    if spec["abi_version"] >= 2:
        shapes.update({
            "select_mask": ((n, A, T), torch.bool),
            "select_force": ((n, T), torch.bool),
            "select_range": ((n, A, 2), torch.int32),
            "ptr_select_range": ((n, T, 2), torch.int32),
            "selection": ((n, T), torch.bool),
        })
    return shapes


def make_buffers(spec: dict, n: int, pin: bool = False) -> dict[str, np.ndarray]:
    """Buffers per the contract. pin=True backs them with pinned (page-locked)
    host memory, so the trainer can copy them to the GPU asynchronously."""
    return {k: torch.zeros(shape, dtype=dt, pin_memory=pin).numpy() for k, (shape, dt) in buffer_shapes(spec, n).items()}


OBS_KEYS = ("types", "feats", "type_mask", "ptr_mask", "priv_types", "priv_feats")
SELECT_KEYS = ("select_mask", "select_force", "select_range", "ptr_select_range")


class VecEnv:
    """Any class implementing the contract (balatro_env.VecEnv, toyenv.VecEnv),
    with its buffers exposed as CPU torch tensors sharing the same memory."""

    def __init__(self, env_cls, n_envs, n_threads=0, seed=0, gamma=0.99, config="{}", pin=False):
        try:
            self.spec = env_cls.spec(config)
        except TypeError:  # v1 envs take no config in spec()
            self.spec = env_cls.spec()
        assert self.spec["abi_version"] in (1, 2), self.spec
        self.n = n_envs
        self.np = make_buffers(self.spec, n_envs, pin)
        self.env = env_cls(n_envs, n_threads, seed, gamma, config, self.np)
        self.t = {k: torch.from_numpy(v) for k, v in self.np.items()}
        self.has_select = "selection" in self.t
        self.obs_keys = OBS_KEYS + (SELECT_KEYS if self.has_select else ())

    def reset(self):
        self.env.reset()

    def step(self, actions: torch.Tensor, selection: torch.Tensor | None = None):
        self.t["actions"].copy_(actions)
        if self.has_select:
            if selection is None:
                self.t["selection"].zero_()
            else:
                self.t["selection"].copy_(selection)
        self.env.step()

    def log(self):
        return self.env.log()


def random_legal(t: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Uniform over legal types, then over that type's legal slots, then a
    uniformly sized random selection within the allowed range."""
    type_mask, ptr_mask = t["type_mask"], t["ptr_mask"]
    n = len(type_mask)
    a_type = torch.multinomial(type_mask.float(), 1).squeeze(1)
    rows = ptr_mask[torch.arange(n), a_type]
    has_ptr = rows.any(1)
    ptr = torch.multinomial(rows.float() + (~has_ptr).unsqueeze(1).float(), 1).squeeze(1)
    actions = torch.stack([a_type, ptr], 1).int()
    if "selection" not in t:
        return actions, None
    lo, hi = selection_range(t, a_type, ptr)
    sel = torch.zeros_like(t["select_force"])
    smask = t["select_mask"][torch.arange(n), a_type]
    for i in torch.nonzero(hi > 0).flatten().tolist():
        forced = torch.nonzero(t["select_force"][i]).flatten()
        free = torch.nonzero(smask[i] & ~t["select_force"][i]).flatten()
        k_lo = max(0, int(lo[i]) - len(forced))
        k_hi = min(len(free), int(hi[i]) - len(forced))
        k = int(torch.randint(k_lo, k_hi + 1, ()))
        sel[i, forced] = True
        sel[i, free[torch.randperm(len(free))[:k]]] = True
    return actions, sel


def selection_range(t: dict, a_type: torch.Tensor, ptr: torch.Tensor):
    """(lo, hi) per row, by the contract: (0, 0) for types without a select row;
    else per pointer slot if the type takes a pointer and that range is nonzero,
    else per type."""
    n = len(a_type)
    rows = torch.arange(n, device=a_type.device)
    by_type = t["select_range"][rows, a_type]
    by_ptr = t["ptr_select_range"][rows, ptr]
    use_ptr = (by_ptr[:, 1] > 0) & t["ptr_mask"][rows, a_type].any(1)
    r = torch.where(use_ptr.unsqueeze(1), by_ptr, by_type)
    r = r * t["select_mask"][rows, a_type].any(1, keepdim=True)
    return r[:, 0], r[:, 1]
