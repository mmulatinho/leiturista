"""Avalia scene_medidor e scene_legivel na base manual data/medidorseparados.

Pastas (rotulo manual por pasta):
- medidor     -> tem medidor, presumivelmente legivel
- medidoruim  -> tem medidor, ruim/ilegivel ou problematica
- ntem        -> nao tem medidor

Uso:
  .venv\\Scripts\\python.exe scripts\\avaliar_medidorseparados.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "medidorseparados"
OUT = ROOT / "logs" / "avaliar_medidorseparados.json"
MODELS = ROOT / "models"


def load_cls(path: Path):
    from leiturista.scene import build_model

    ck = torch.load(path, map_location="cpu")
    m = build_model(pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), float(ck["threshold"])


@torch.no_grad()
def score_folder(model, fotos: list[Path], batch: int = 32) -> np.ndarray:
    from leiturista.scene import _eval_tf

    out = []
    for i in range(0, len(fotos), batch):
        chunk = fotos[i : i + batch]
        xs = []
        for p in chunk:
            try:
                xs.append(_eval_tf(Image.open(p).convert("RGB")))
            except Exception:
                xs.append(torch.zeros(3, 224, 224))
        x = torch.stack(xs)
        out.append(torch.sigmoid(model(x).squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def metrics(y_true: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n": int(len(y_true)),
        "threshold": thr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "p_mean": float(p.mean()) if len(p) else None,
        "p_p05": float(np.percentile(p, 5)) if len(p) else None,
        "p_p95": float(np.percentile(p, 95)) if len(p) else None,
    }


def main():
    folders = {
        "medidor": sorted((BASE / "medidor").glob("*")),
        "medidoruim": sorted((BASE / "medidoruim").glob("*")),
        "ntem": sorted((BASE / "ntem").glob("*")),
    }
    for k, v in folders.items():
        print(f"{k}: {len(v)}")

    results = {"folders": {k: len(v) for k, v in folders.items()}, "models": {}}

    # scene_medidor: positivo = tem medidor (medidor + medidoruim), negativo = ntem
    m_med, thr_med = load_cls(MODELS / "scene_medidor.pt")
    p_medidor = score_folder(m_med, folders["medidor"])
    p_medidoruim = score_folder(m_med, folders["medidoruim"])
    p_ntem = score_folder(m_med, folders["ntem"])
    y_med = np.concatenate([
        np.ones(len(p_medidor)),
        np.ones(len(p_medidoruim)),
        np.zeros(len(p_ntem)),
    ])
    p_med = np.concatenate([p_medidor, p_medidoruim, p_ntem])
    results["models"]["scene_medidor"] = {
        "mapping": "positivo=medidor+medidoruim, negativo=ntem",
        "overall": metrics(y_med, p_med, thr_med),
        "by_folder": {
            "medidor": metrics(np.ones(len(p_medidor)), p_medidor, thr_med),
            "medidoruim": metrics(np.ones(len(p_medidoruim)), p_medidoruim, thr_med),
            "ntem": metrics(np.zeros(len(p_ntem)), p_ntem, thr_med),
        },
    }

    # scene_legivel: positivo = medidor (bom/legivel), negativo = medidoruim
    # ntem excluido por ambiguidade (sem medidor != ilegivel)
    m_leg, thr_leg = load_cls(MODELS / "scene_legivel.pt")
    p_leg_medidor = score_folder(m_leg, folders["medidor"])
    p_leg_ruim = score_folder(m_leg, folders["medidoruim"])
    y_leg = np.concatenate([np.ones(len(p_leg_medidor)), np.zeros(len(p_leg_ruim))])
    p_leg = np.concatenate([p_leg_medidor, p_leg_ruim])
    results["models"]["scene_legivel"] = {
        "mapping": "positivo=medidor, negativo=medidoruim (ntem excluido)",
        "overall": metrics(y_leg, p_leg, thr_leg),
        "by_folder": {
            "medidor": metrics(np.ones(len(p_leg_medidor)), p_leg_medidor, thr_leg),
            "medidoruim": metrics(np.zeros(len(p_leg_ruim)), p_leg_ruim, thr_leg),
            "ntem_excluido_n": len(folders["ntem"]),
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSALVO: {OUT}")
    print(json.dumps(results["models"]["scene_medidor"]["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(results["models"]["scene_legivel"]["overall"], ensure_ascii=False, indent=2))

    # resumo legivel
    for name, mr in results["models"].items():
        o = mr["overall"]
        print(f"\n== {name} == thr={o['threshold']:.3f} n={o['n']}")
        print(f"acc={o['accuracy']:.3%} prec={o['precision']:.3%} rec={o['recall']:.3%} f1={o['f1']:.3%}")
        print(f"tp={o['tp']} tn={o['tn']} fp={o['fp']} fn={o['fn']}")


if __name__ == "__main__":
    main()
