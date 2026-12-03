"""Gera CSV de rotulos para treinar scene_medidor/scene_legivel com data/medidorseparados.

Rotulo manual por pasta:
  medidor/    -> tem medidor, legivel      (llm_meter_visible=True,  llm_display_readable=True)
  medidoruim/ -> tem medidor, dificil ler  (llm_meter_visible=True,  llm_display_readable=False)
  ntem/       -> nao tem medidor           (llm_meter_visible=False, llm_display_readable=False)

Saida: data/medidorseparados_labels.csv (compativel com leiturista.scene.read_labels)

Uso:
  .venv\\Scripts\\python.exe scripts\\preparar_scene_medidorseparados.py

Treino (voce roda):
  .venv\\Scripts\\python.exe -m leiturista.cli train-scene ^
    --target readable ^
    --labels data\\medidorseparados_labels.csv ^
    --fotos-dir data\\medidorseparados ^
    --out models\\scene_legivel_medidorseparados.pt ^
    --experiment scene-legivel-medidorseparados

  # opcional: treinar tambem scene_medidor com a base manual
  .venv\\Scripts\\python.exe -m leiturista.cli train-scene ^
    --target meter ^
    --labels data\\medidorseparados_labels.csv ^
    --fotos-dir data\\medidorseparados ^
    --out models\\scene_medidor_medidorseparados.pt ^
    --experiment scene-medidor-medidorseparados
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "medidorseparados"
OUT = ROOT / "data" / "medidorseparados_labels.csv"

MAP = {
    "medidor": {"llm_meter_visible": "True", "llm_display_readable": "True"},
    "medidoruim": {"llm_meter_visible": "True", "llm_display_readable": "False"},
    "ntem": {"llm_meter_visible": "False", "llm_display_readable": "False"},
}


def lote_from_name(name: str) -> str:
    m = re.match(r"(PSP_EXTRATLEITIMPL_\d+_\d+)_", name)
    return m.group(1) if m else "unknown"


def main() -> None:
    rows = []
    for folder, labels in MAP.items():
        for p in sorted((BASE / folder).glob("*")):
            if not p.is_file():
                continue
            rows.append(
                {
                    "file": f"{folder}/{p.name}",
                    "lote": lote_from_name(p.name),
                    "llm_meter_visible": labels["llm_meter_visible"],
                    "llm_display_readable": labels["llm_display_readable"],
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "lote", "llm_meter_visible", "llm_display_readable"], delimiter=";")
        w.writeheader()
        w.writerows(rows)

    from collections import Counter

    print(f"SALVO: {OUT} ({len(rows)} linhas)")
    print("por pasta:", dict(Counter(r["file"].split("/")[0] for r in rows)))
    print("meter_visible:", dict(Counter(r["llm_meter_visible"] for r in rows)))
    print("display_readable:", dict(Counter(r["llm_display_readable"] for r in rows)))


if __name__ == "__main__":
    main()
