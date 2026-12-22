"""
Entraîne le modèle qui tourne dans la page web.

Le modèle apprend, sur la fuite RockYou, quel caractère suit les trois précédents
(modèle de Markov d'ordre 3, lissé vers l'ordre 2, 1 puis 0). La probabilité d'un mot
de passe est ensuite convertie en nombre d'essais par la méthode de Monte-Carlo de
Dell'Amico et Filippone (2015).

Un mot de passe sur 50 est mis de côté AVANT l'entraînement et ne sert qu'à l'évaluation.
Aucun mot de passe n'est écrit dans les fichiers produits.

    python src/train_web_model.py chemin/vers/rockyou.txt
"""
import gzip, hashlib, json, sys
from pathlib import Path
import numpy as np

A = 96                      # 95 caractères ASCII imprimables + 0 pour début/fin
SCALE = 12                  # 1 bit = 12 unités dans les tables sur 8 bits
MIN_CONTEXT = 1500          # contextes de 3 caractères gardés
OUT = Path(__file__).resolve().parent.parent / "docs" / "model"


def load(path):
    raw = np.fromfile(path, dtype=np.uint8)
    raw = raw[raw != 13]
    ends = np.flatnonzero(raw == 10)
    starts = np.r_[0, ends[:-1] + 1]
    length = ends - starts
    bad = np.r_[0, np.cumsum(((raw < 32) | (raw > 126)) & (raw != 10))]
    ok = (length >= 4) & (length <= 30) & (bad[ends] == bad[starts])
    return raw, starts[ok], ends[ok]


def symbols(raw, starts, ends):
    """Suite de symboles : chaque mot de passe est suivi d'un 0."""
    keep = np.zeros(len(raw) + 1, dtype=np.int8)
    keep[starts] += 1
    keep[ends + 1] -= 1
    s = raw[np.cumsum(keep, dtype=np.int8)[:-1] > 0].copy()
    s[s == 10] = 31
    return (s - 31).astype(np.int64)


def contexts(s):
    p1 = np.r_[0, s[:-1]]
    p2 = np.where(p1 == 0, 0, np.r_[0, 0, s[:-2]])
    p3 = np.where(p2 == 0, 0, np.r_[0, 0, 0, s[:-3]])
    return p3, p2, p1


def train(s):
    c4 = np.zeros(A ** 4, dtype=np.int32)
    p3, p2, p1 = contexts(s)
    step = 24_000_000
    for i in range(0, len(s), step):
        j = slice(i, i + step)
        c4 += np.bincount(((p3[j] * A + p2[j]) * A + p1[j]) * A + s[j], minlength=A ** 4).astype(np.int32)
    c4 = c4.reshape(A ** 3, A)
    c3 = c4.reshape(A, A * A, A).sum(0, dtype=np.int64)
    c2 = c3.reshape(A, A, A).sum(0)
    c1 = c2.sum(0)
    p = (c1 + 1) / (c1.sum() + A)
    p = (c2 + 20 * p) / (c2.sum(1, keepdims=True) + 20)
    prob3 = (c3 + 20 * np.tile(p, (A, 1))) / (c3.sum(1, keepdims=True) + 20)
    total = c4.sum(1, dtype=np.int64)
    kept = np.flatnonzero(total >= MIN_CONTEXT)
    prob4 = (c4[kept] + 20 * prob3[kept % (A * A)]) / (total[kept, None] + 20)
    q = lambda x: np.clip(np.rint(-np.log2(x) * SCALE), 0, 255).astype(np.uint8)
    return q(prob3), kept.astype(np.uint32), q(prob4)


class Model:
    def __init__(self, t3, kept, t4):
        self.t3, self.t4 = t3, t4
        self.index = np.full(A ** 3, -1, dtype=np.int32)
        self.index[kept] = np.arange(len(kept))
        self.cum3, self.cum4 = (np.cumsum(self.norm(t), 1) for t in (t3, t4))

    @staticmethod
    def norm(t):
        p = 2.0 ** (-t / SCALE)
        return p / p.sum(1, keepdims=True)

    def rows(self, p3, p2, p1):
        return self.index[(p3 * A + p2) * A + p1], p2 * A + p1

    def bits(self, s):
        i4, i3 = self.rows(*contexts(s))
        q = np.where(i4 >= 0, self.t4[np.maximum(i4, 0), s], self.t3[i3, s]) / SCALE
        ends = np.flatnonzero(s == 0)
        c = np.cumsum(q)[ends]
        return np.diff(np.r_[0, c])

    def sample(self, n, rng):
        p3 = p2 = p1 = np.zeros(n, dtype=np.int64)
        bits, alive = np.zeros(n), np.ones(n, bool)
        for _ in range(40):
            i4, i3 = self.rows(p3, p2, p1)
            cum = np.where((i4 >= 0)[:, None], self.cum4[np.maximum(i4, 0)], self.cum3[i3])
            c = np.minimum((cum < rng.random(n)[:, None]).sum(1), A - 1)
            q = np.where(i4 >= 0, self.t4[np.maximum(i4, 0), c], self.t3[i3, c]) / SCALE
            bits += np.where(alive, q, 0)
            alive &= c != 0
            p3, p2, p1 = p2, p1, c
            if not alive.any():
                break
        return bits[~alive]


def guess_curve(bits):
    """log2(nombre d'essais) en fonction de -log2(probabilité)."""
    b = np.sort(bits)
    guesses = np.cumsum(2.0 ** (b - np.log2(len(b))))
    x = np.arange(8, 121)
    k = np.searchsorted(b, x)
    y = np.where(k > 20, np.log2(np.maximum(guesses[np.maximum(k - 1, 0)], 1)), np.nan)
    ok = ~np.isnan(y) & (k < len(b) - 50)
    # au-delà des tirages, on prolonge à pente 1 : chaque bit double le nombre d'essais
    last = np.flatnonzero(ok)[-1]
    first = np.flatnonzero(ok)[0]
    y[last + 1:] = y[last] + (x[last + 1:] - x[last])
    y[:first] = np.maximum(0, y[first] - (x[first] - x[:first]))
    return x, np.maximum.accumulate(y)


def main(path):
    raw, starts, ends = load(path)
    test = np.arange(len(starts)) % 50 == 0
    top = [raw[a:b].tobytes() for a, b in zip(starts[:50_000], ends[:50_000])]
    model_tables = train(symbols(raw, starts[~test], ends[~test]))
    model = Model(*model_tables)
    x, y = guess_curve(model.sample(300_000, np.random.default_rng(42)))
    held = np.interp(model.bits(symbols(raw, starts[test], ends[test])), x, y)

    OUT.mkdir(parents=True, exist_ok=True)
    t3, kept, t4 = model_tables
    blob = np.uint32([len(kept)]).tobytes() + kept.tobytes() + t3.tobytes() + t4.tobytes()
    (OUT / "markov.bin").write_bytes(gzip.compress(blob, 9, mtime=0))
    ranks = b"".join(hashlib.sha256(p).digest()[:4] for p in top)
    (OUT / "rangs.bin").write_bytes(ranks)
    share = lambda n: round(float((held <= np.log2(n)).mean()), 4)
    meta = {
        "entrainement": int((~test).sum()), "test": int(test.sum()), "contextes": len(kept),
        "echelle": SCALE, "x0": int(x[0]), "courbe": [round(float(v), 2) for v in y],
        "casses": {"1e6": share(1e6), "1e8": share(1e8), "1e10": share(1e10), "1e12": share(1e12), "1e14": share(1e14)},
    }
    (OUT / "markov.json").write_text(json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "courbe"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
