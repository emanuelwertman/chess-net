"""Board / move encodings (see DESIGN.md section 2).

Layout summary
--------------
* Everything is from the side-to-move (STM) perspective; black-to-move positions are
  mirrored vertically (``sq ^ 56``).
* Packed position: ``bb`` int64[12] (own P,N,B,R,Q,K then opponent P,N,B,R,Q,K) and
  ``meta`` uint8[3] (castling bits, en-passant file or 8, halfmove clock).
* Planes: float ``[19, 8, 8]`` indexed ``[plane, rank, file]`` (see ``unpack_planes``).
* Policy index: ``plane*64 + from_sq_stm`` with 73 move planes (AlphaZero 8x8x73).
"""
from __future__ import annotations

import math

import chess
import numpy as np
import torch

NUM_PLANES = 19
POLICY_SIZE = 4672

_BB_H1, _BB_A1, _BB_H8, _BB_A8 = chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8
_flip = chess.flip_vertical

# ---------------------------------------------------------------------------
# Move tables
# ---------------------------------------------------------------------------
_QUEEN_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
_KNIGHT_DELTAS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
# promo code: 0 = none or queen, 1 = knight, 2 = bishop, 3 = rook
_PROMO_CODE = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}
_CODE_PROMO = {1: chess.KNIGHT, 2: chess.BISHOP, 3: chess.ROOK}

# _MOVE_TABLE[(from_stm*64 + to_stm)*4 + promo_code] -> plane or -1
_MOVE_TABLE: list[int] = [-1] * (64 * 64 * 4)
# _INDEX_FROM/_INDEX_TO/_INDEX_PROMO[index] (STM coords; _INDEX_TO == -1 if off-board)
_INDEX_FROM = [0] * POLICY_SIZE
_INDEX_TO = [-1] * POLICY_SIZE
_INDEX_PROMO = [0] * POLICY_SIZE


def _build_tables() -> None:
    for plane in range(73):
        if plane < 56:
            d, k = divmod(plane, 7)
            dx, dy = _QUEEN_DIRS[d][0] * (k + 1), _QUEEN_DIRS[d][1] * (k + 1)
            promo = 0
        elif plane < 64:
            dx, dy = _KNIGHT_DELTAS[plane - 56]
            promo = 0
        else:
            pi, dxi = divmod(plane - 64, 3)
            dx, dy = dxi - 1, 1
            promo = pi + 1
        for frm in range(64):
            fx, fy = frm & 7, frm >> 3
            tx, ty = fx + dx, fy + dy
            idx = plane * 64 + frm
            _INDEX_FROM[idx] = frm
            _INDEX_PROMO[idx] = promo
            if 0 <= tx < 8 and 0 <= ty < 8:
                to = ty * 8 + tx
                _INDEX_TO[idx] = to
                _MOVE_TABLE[(frm * 64 + to) * 4 + promo] = plane


_build_tables()


def move_to_index(move: chess.Move, board: chess.Board) -> int:
    """Policy index of ``move`` (board = position before the move)."""
    x = 56 if board.turn == chess.BLACK else 0
    plane = _MOVE_TABLE[(((move.from_square ^ x) * 64 + (move.to_square ^ x)) * 4) + _PROMO_CODE[move.promotion]]
    if plane < 0:
        raise ValueError(f"move {move} not representable in policy encoding")
    return plane * 64 + (move.from_square ^ x)


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of ``move_to_index``; adds promotion=QUEEN for queen-like pawn moves to the last rank."""
    index = int(index)
    if not 0 <= index < POLICY_SIZE:
        raise ValueError(f"policy index out of range: {index}")
    to_stm = _INDEX_TO[index]
    if to_stm < 0:
        raise ValueError(f"policy index {index} points off the board")
    x = 56 if board.turn == chess.BLACK else 0
    frm = _INDEX_FROM[index] ^ x
    to = to_stm ^ x
    promo = _CODE_PROMO.get(_INDEX_PROMO[index])
    if promo is None and (to >> 3) in (0, 7) and board.pawns & (1 << frm) \
            and index < 56 * 64:
        promo = chess.QUEEN
    return chess.Move(frm, to, promo)


def legal_move_indices(board: chess.Board) -> tuple[np.ndarray, list[chess.Move]]:
    """Policy indices of all legal moves, aligned with the returned move list."""
    moves = list(board.legal_moves)
    return np.fromiter((move_to_index(m, board) for m in moves), dtype=np.int64, count=len(moves)), moves


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """bool[4672] mask of legal moves."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    idx, _ = legal_move_indices(board)
    mask[idx] = True
    return mask


# ---------------------------------------------------------------------------
# Board encoding
# ---------------------------------------------------------------------------
def _encode_raw(board: chess.Board) -> tuple[list[int], tuple[int, int, int]]:
    """Return (12 uint64 masks in STM perspective, (castling, ep_file, halfmove))."""
    white = board.turn == chess.WHITE
    own = board.occupied_co[board.turn]
    opp = board.occupied_co[not board.turn]
    pcs = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    masks = [own & p for p in pcs] + [opp & p for p in pcs]
    if not white:
        masks = [_flip(m) for m in masks]
    cr = board.castling_rights
    if white:
        c = (1 if cr & _BB_H1 else 0) | (2 if cr & _BB_A1 else 0) | (4 if cr & _BB_H8 else 0) | (8 if cr & _BB_A8 else 0)
    else:
        c = (1 if cr & _BB_H8 else 0) | (2 if cr & _BB_A8 else 0) | (4 if cr & _BB_H1 else 0) | (8 if cr & _BB_A1 else 0)
    ep = 8
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = board.ep_square & 7
    hm = board.halfmove_clock
    return masks, (c, ep, 255 if hm > 255 else hm)


def encode_board(board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
    """Pack a board: (bb int64[12], meta uint8[3])."""
    masks, meta = _encode_raw(board)
    return np.array(masks, dtype=np.uint64).view(np.int64), np.array(meta, dtype=np.uint8)


def encode_boards(boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
    """Pack many boards: (int64[N,12], uint8[N,3])."""
    n = len(boards)
    flat: list[int] = []
    metas: list[tuple[int, int, int]] = []
    for b in boards:
        m, mt = _encode_raw(b)
        flat.extend(m)
        metas.append(mt)
    bb = np.array(flat, dtype=np.uint64).reshape(n, 12).view(np.int64)
    meta = np.array(metas, dtype=np.uint8).reshape(n, 3)
    return bb, meta


# ---------------------------------------------------------------------------
# Plane unpacking (torch, device-agnostic)
# ---------------------------------------------------------------------------
_CONST_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _consts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c = _CONST_CACHE.get(device)
    if c is None:
        c = (
            torch.arange(64, dtype=torch.int64, device=device),
            torch.arange(4, dtype=torch.int64, device=device),
            torch.arange(8, dtype=torch.int64, device=device),
        )
        _CONST_CACHE[device] = c
    return c


def unpack_planes(bb: torch.Tensor, meta: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """bb int64[B,12], meta uint8[B,3] -> planes ``dtype`` [B,19,8,8] on the same device."""
    dev = bb.device
    shifts, cbits, files = _consts(dev)
    B = bb.shape[0]
    out = torch.empty(B, NUM_PLANES, 8, 8, dtype=dtype, device=dev)
    # arithmetic shift of negative int64 sign-extends, but & 1 keeps bit 63 correct.
    out[:, :12] = ((bb.unsqueeze(-1) >> shifts) & 1).reshape(B, 12, 8, 8).to(dtype)
    m = meta.to(torch.int64)
    out[:, 12:16] = ((m[:, 0:1] >> cbits) & 1).to(dtype)[:, :, None, None]
    out[:, 16] = 0
    out[:, 16, 5, :] = (m[:, 1:2] == files).to(dtype)  # file 8 (none) matches nothing
    out[:, 17] = (m[:, 2].to(torch.float32) / 100.0).to(dtype)[:, None, None]
    out[:, 18] = 1
    return out


def board_to_planes(board: chess.Board) -> np.ndarray:
    """float32[19,8,8] planes for one board (via encode_board + unpack_planes)."""
    bb, meta = encode_board(board)
    return unpack_planes(torch.from_numpy(bb)[None], torch.from_numpy(meta)[None])[0].numpy()


# ---------------------------------------------------------------------------
# Value conversions
# ---------------------------------------------------------------------------
_CP_K = 0.00368208


def wdl_from_q(q: torch.Tensor, draw_scale: float = 0.5) -> torch.Tensor:
    """q in [-1,1] -> [...,3] (W,D,L) with W-L == q and W+D+L == 1."""
    d = draw_scale * (1.0 - q.abs())
    w = (1.0 + q) / 2.0 - d / 2.0
    l = (1.0 - q) / 2.0 - d / 2.0
    return torch.stack([w, d, l], dim=-1)


def cp_to_q(cp: float) -> float:
    """Lichess win% model: q = 2/(1+exp(-k*cp)) - 1."""
    x = -_CP_K * cp
    if x > 700:
        return -1.0
    return 2.0 / (1.0 + math.exp(x)) - 1.0


def q_to_cp(q: float) -> int:
    """Inverse of ``cp_to_q`` (q clamped to +-0.999)."""
    q = max(-0.999, min(0.999, float(q)))
    return int(round(math.log((1.0 + q) / (1.0 - q)) / _CP_K))
