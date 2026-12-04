"""Selective activation checkpointing with use_reentrant=False and safe fallback."""


def apply_selective_checkpoint(blocks, checkpoint_every: int = 2):
    import torch  # type: ignore
    from torch.utils.checkpoint import checkpoint  # type: ignore

    def forward_blocks(x):
        for idx, block in enumerate(blocks):
            if idx % checkpoint_every == 0 and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True)
            else:
                x = block(x)
        return x

    return forward_blocks


if __name__ == "__main__":
    try:
        import torch  # type: ignore

        layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU()) for _ in range(4)])
        fn = apply_selective_checkpoint(layers, checkpoint_every=2)
        inp = torch.randn(4, 32, requires_grad=True)
        out = fn(inp).sum()
        out.backward()
        assert inp.grad is not None
        print("Selective checkpoint grad norm:", round(float(inp.grad.norm()), 4))
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
