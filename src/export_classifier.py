"""
Convertit le Gradient Boosting entraîné par model_trainer.py en fichier lisible par la page web.
Un nœud = 8 octets : caractéristique (-1 pour une feuille), seuil, position du fils droit, valeur.

    python src/export_classifier.py chemin/vers/password_model.pkl
"""
import gzip, json, sys
from pathlib import Path
import joblib
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "docs" / "model"
NODE = np.dtype([("f", "<i1"), ("t", "u1"), ("d", "<u2"), ("v", "<f4")])


def main(path):
    saved = joblib.load(path)
    gb = saved["model"]
    roots, nodes = [], []
    for round_ in gb.estimators_:
        for est in round_:
            t = est.tree_
            roots.append(sum(map(len, nodes)))
            n = np.zeros(t.node_count, NODE)
            leaf = t.children_left == -1
            n["f"] = np.where(leaf, -1, t.feature)
            n["t"] = np.where(leaf, 0, np.floor(t.threshold))      # toutes les mesures sont entières
            n["d"] = np.where(leaf, 0, t.children_right)
            n["v"] = np.where(leaf, t.value[:, 0, 0] * gb.learning_rate, 0)
            assert (t.children_left[~leaf] == np.flatnonzero(~leaf) + 1).all()
            nodes.append(n)
    prior = np.log(np.clip(gb.init_.class_prior_, 1e-9, 1))
    (OUT / "classeur.bin").write_bytes(gzip.compress(np.concatenate(nodes).tobytes(), 9, mtime=0))
    (OUT / "classeur.json").write_text(json.dumps({
        "racines": roots, "depart": prior.tolist(), "mesures": saved["feature_names"],
        "exactitude": round(float(saved["cv_mean"]), 4), "ecart": round(float(saved["cv_std"]), 4)}))
    print(len(roots), "arbres,", sum(map(len, nodes)), "nœuds")


if __name__ == "__main__":
    main(sys.argv[1])
