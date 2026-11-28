"""Static no-NxN / no-stub audit and GPU VRAM preflight unit tests.

Compatible with both `pytest` and `python3 -m unittest`.
"""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

from src.utils.env_probe import probe_environment

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


class TestStaticAndVRAMPreflight(unittest.TestCase):
    def test_zero_dense_nxn_and_zero_todo_stubs_in_codebase(self) -> None:
        """L0 static audit: verify all Python files parse cleanly and contain no dense N x N ops or TODO stubs."""
        root = Path(".")
        py_files = sorted(
            list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py"))
        )
        self.assertGreater(len(py_files), 8)

        forbidden_patterns = [
            re.compile(r"\bTODO\b"),
            re.compile(r"\bFIXME\b"),
            re.compile(r"to_dense_adj\s*\("),
            re.compile(r"torch\.zeros\s*\(\s*num_nodes\s*,\s*num_nodes"),
            re.compile(r"np\.zeros\s*\(\s*\(\s*num_nodes\s*,\s*num_nodes"),
        ]
        for fpath in py_files:
            src_text = fpath.read_text(encoding="utf-8")
            # 1. Valid Python syntax
            tree = ast.parse(src_text, filename=str(fpath))
            # 2. No empty `pass`-only function bodies in core modules
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = node.body
                    # Strip docstring if present
                    if (
                        body
                        and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)
                    ):
                        body = body[1:]
                    if len(body) == 1 and isinstance(body[0], ast.Pass):
                        self.fail(f"Found stub pass-only function {node.name} in {fpath}")
            # 3. Forbidden dense / TODO patterns
            for pat in forbidden_patterns:
                if pat.search(src_text):
                    self.fail(f"Forbidden pattern {pat.pattern} found in {fpath}")

    def test_env_probe_read_only_structure(self) -> None:
        rep = probe_environment()
        for key in ("python_version", "platform", "packages", "cuda", "disk_free_gb", "blockers"):
            self.assertIn(key, rep)

    @unittest.skipIf(
        torch is None or not torch.cuda.is_available(),
        "CUDA GPU unavailable (L4 GPU VRAM preflight must be executed on local RTX 4060)",
    )
    def test_gpu_bf16_and_sparse_batch_budget(self) -> None:
        """L4 GPU test: runs on local RTX 4060 during Codex Gate A."""
        from src.models.trmc_gad import TRMCGADModel

        device = torch.device("cuda:0")
        self.assertTrue(torch.cuda.is_bf16_supported(), "BF16 unsupported on CUDA device")
        torch.cuda.reset_peak_memory_stats(device)
        model = TRMCGADModel(in_dim=347, mode="M4", hidden_dim=64).to(device)
        bsz = 256
        sub_x = torch.randn(bsz + 512, 347, device=device)
        edge_index = torch.randint(0, bsz + 512, (2, bsz * 15), device=device)
        out = model.forward_microbatch(
            sub_x=sub_x,
            edge_index=edge_index,
            target_valid_mask=torch.ones(bsz, 347, device=device),
            target_has_valid_feat=torch.ones(bsz, dtype=torch.bool, device=device),
            target_node_ids=torch.arange(bsz, device=device),
            hist_seq_emb=torch.randn(bsz, 8, 64, device=device),
            hist_seq_dt=torch.rand(bsz, 8, device=device) * 10.0,
            hist_lengths=torch.full((bsz,), 4, dtype=torch.long, device=device),
            hist_recency=torch.rand(bsz, device=device) * 5.0,
            hist_degree=torch.full((bsz,), 3.0, device=device),
            rel_stats=None,  # replaced below
        ) if False else None
        # Real forward with fitted ReliabilityScaleStats
        from src.models.reliability import ReliabilityScaleStats

        rel = ReliabilityScaleStats(k0=4.0, tau_d=2.0, d0=3.0)
        out = model.forward_microbatch(
            sub_x=sub_x,
            edge_index=edge_index,
            target_valid_mask=torch.ones(bsz, 347, device=device),
            target_has_valid_feat=torch.ones(bsz, dtype=torch.bool, device=device),
            target_node_ids=torch.arange(bsz, device=device),
            hist_seq_emb=torch.randn(bsz, 8, 64, device=device),
            hist_seq_dt=torch.rand(bsz, 8, device=device) * 10.0,
            hist_lengths=torch.full((bsz,), 4, dtype=torch.long, device=device),
            hist_recency=torch.rand(bsz, device=device) * 5.0,
            hist_degree=torch.full((bsz,), 3.0, device=device),
            rel_stats=rel,
            neg_queue_zhat=torch.randn(1024, 64, device=device),
            neg_queue_ids=torch.arange(1024, device=device) + 10000,
            use_amp_bf16=True,
        )
        out["loss"].backward()
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        self.assertLessEqual(peak_gib, 6.3, f"Peak VRAM {peak_gib:.3f} GiB exceeded 6.3 GiB budget")


if __name__ == "__main__":
    unittest.main()
