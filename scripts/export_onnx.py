"""Export a ChessNet export.pt to ONNX (dynamic batch) and verify against PyTorch on real positions.

    python scripts/export_onnx.py models/finetune_xl/export.pt cpp/nets/xl.onnx [--verify 500]

Input  "planes": float32 [B,19,8,8]   (chessnet.encoding.unpack_planes layout)
Output "policy": float32 [B,4672]     (raw logits, index = plane*64 + from_sq in side-to-move coordinates)
Output "value":  float32 [B,3]        (W,D,L logits; softmax them, v = pW - pL)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessnet.encoding import board_to_planes  # noqa: E402
from chessnet.model import load_exported  # noqa: E402


def export(pt: str, out: str, opset: int = 17):
    model, cfg = load_exported(pt, "cpu")
    model.eval()
    x = torch.zeros(2, 19, 8, 8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (x,), out, input_names=["planes"], output_names=["policy", "value"],
                          dynamic_axes={"planes": {0: "b"}, "policy": {0: "b"}, "value": {0: "b"}},
                          opset_version=opset, dynamo=False)
    return model, cfg


def sample_positions(n: int, seed: int = 0):
    """Random-ish real positions: play random-but-sensible games (random legal moves from varied openings)."""
    import chess
    rng = np.random.default_rng(seed)
    boards = []
    while len(boards) < n:
        b = chess.Board()
        for ply in range(int(rng.integers(0, 120))):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        if not b.is_game_over():
            boards.append(b)
    return boards


def verify(model, onnx_path: str, n: int):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    boards = sample_positions(n)
    x = np.stack([board_to_planes(b) for b in boards]).astype(np.float32)
    with torch.no_grad():
        p_t, v_t = model(torch.from_numpy(x))
    p_o, v_o = sess.run(None, {"planes": x})
    dp = np.abs(p_t.numpy() - p_o).max()
    dv = np.abs(v_t.numpy() - v_o).max()
    agree = (p_t.numpy().argmax(1) == p_o.argmax(1)).mean()
    print(f"verify {n} positions: max|dpolicy|={dp:.2e} max|dvalue|={dv:.2e} argmax agree={agree:.4f}")
    return dp, dv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("out")
    ap.add_argument("--verify", type=int, default=500)
    a = ap.parse_args()
    m, cfg = export(a.pt, a.out)
    print("exported", a.out, cfg)
    if a.verify:
        verify(m, a.out, a.verify)
