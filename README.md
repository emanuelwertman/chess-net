# ChessNet

A neural-network chess engine: a residual policy + value network with Monte Carlo tree search,
trained on Lichess games, Stockfish evaluations and self-play on Texas A&M's ACES supercomputer.

## Install

```
pip install -e .
```

## Play

```
python -m chessnet.web --models-dir models/      # browser UI at http://127.0.0.1:8000
python -m chessnet.engine --model model.pt --nodes 800   # UCI engine
```

## Train

```
python -m chessnet.train --config configs/large.yaml
```
