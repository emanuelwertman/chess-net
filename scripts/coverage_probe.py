"""One-off: what fraction of human game positions (ply >= 16) appear in the Lichess eval DB?"""
import io, os, random, sys, time, collections
import chess.pgn, zstandard
S = os.environ["SCRATCH"] + "/chess/raw/"
N_GAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
rng = random.Random(0)
def stream(p):
    f = open(p, "rb")
    return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="replace")
keys = {}  # fen key -> rating bin
pgn = stream(S + "lichess_db_standard_rated_2026-11.pgn.zst")
g = 0; t0 = time.time()
while g < N_GAMES:
    game = chess.pgn.read_game(pgn)
    if game is None: break
    h = game.headers
    if "Blitz" not in h.get("Event", "") and "Rapid" not in h.get("Event", ""): continue
    try: we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except Exception: continue
    g += 1
    b = game.board(); mv = list(game.mainline_moves())
    plies = [i for i in range(16, len(mv) - 4)]
    pick = set(rng.sample(plies, min(4, len(plies)))) if plies else set()
    for i, m in enumerate(mv):
        if i in pick:
            r = we if b.turn else be
            keys[" ".join(b.fen().split()[:4])] = r // 200 * 200
        b.push(m)
print(f"games {g} positions {len(keys)} parse {time.time()-t0:.0f}s", flush=True)
hits = collections.Counter(); tot = collections.Counter(keys.values()); n = 0; t0 = time.time()
for line in stream(S + "lichess_db_eval.jsonl.zst"):
    n += 1
    i = line.find('"fen":"')
    k = line[i + 7: line.find('"', i + 7)]
    if k in keys: hits[keys[k]] += 1
    if n % 50_000_000 == 0: print(f"  {n:,} lines {time.time()-t0:.0f}s hits {sum(hits.values())}", flush=True)
print(f"eval lines {n:,} in {time.time()-t0:.0f}s; hits {sum(hits.values())} / {len(keys)}")
for r in sorted(tot): print(f"  rating {r:4d}: {hits[r]:5d} / {tot[r]:6d}  = {hits[r]/tot[r]:.3%}")
