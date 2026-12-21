"""UCI smoke test: python cpp/tests/smoke_uci.py <engine> <weights.onnx> [--selfplay N]"""
import subprocess, sys, time

exe, weights = sys.argv[1], sys.argv[2]
games = int(sys.argv[sys.argv.index("--selfplay") + 1]) if "--selfplay" in sys.argv else 0


class E:
    def __init__(self):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, prefix, timeout=120):
        t0 = time.time(); lines = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise SystemExit("engine died (exit code %r); output so far: %r" % (self.p.wait(timeout=10), lines[-5:]))
            lines.append(l.strip())
            if l.startswith(prefix):
                return lines
            if time.time() - t0 > timeout:
                raise SystemExit("timeout waiting for " + prefix)


e = E()
e.send("uci"); assert any(l == "uciok" for l in e.until("uciok")); print("uci ok")
e.send("setoption name WeightsFile value " + weights); e.send("setoption name Threads value 1")
e.send("isready"); e.until("readyok"); print("net loaded")
e.send("position startpos moves e2e4 e7e5"); e.send("go movetime 1000")
l = e.until("bestmove"); print(l[-1]); assert l[-1].split()[1] not in ("0000", "")
e.send("position startpos"); e.send("go wtime 5000 btime 5000 winc 100 binc 100 movestogo 20")
l = e.until("bestmove"); print(l[-1])
e.send("position startpos"); e.send("go nodes 50"); l = e.until("bestmove"); print(l[-1])
e.send("bench 40"); l = e.until("bench nodes", 300); print(l[-1])
e.send("go infinite"); time.sleep(1); e.send("stop"); print(e.until("bestmove")[-1])
if games:
    import chess
    for g in range(games):
        board = chess.Board(); moves = []
        while not board.is_game_over(claim_draw=True) and len(moves) < 160:
            e.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
            e.send("go wtime 20000 btime 20000 winc 200 binc 200 movestogo 40" if g % 2 else "go movetime 150")
            mv = e.until("bestmove")[-1].split()[1]
            m = chess.Move.from_uci(mv)
            assert m in board.legal_moves, "illegal move %s in %s" % (mv, board.fen())
            board.push(m); moves.append(mv)
        print("game", g, "plies", len(moves), board.result(claim_draw=True))
e.send("quit"); print("SMOKE OK")
