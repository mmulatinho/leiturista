import csv
from pathlib import Path
from PIL import Image
from leiturista.inference import MeterOCR

csv_path = Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_030726_0121/BaseExtracao_03072026_Dia.csv")
batch_dir = csv_path.parent
rows = list(csv.DictReader(open(csv_path, encoding="latin-1"), delimiter=";"))
sample = [r for r in rows if r["Nota de Leitura Atual"].strip().upper() in ("NA", "LNA")][:12]

ocr = MeterOCR()
for i, r in enumerate(sample):
    img_path = batch_dir / r["Foto do medidor"].strip()
    if not img_path.exists():
        continue
    img = Image.open(img_path)
    pred = ocr.predict_image(img)
    print(f"[{i+1}] Foto: {img_path.name[:35]}")
    print(f"  Esperado:  Leitura={r['Posicao do medidor lida']} | Serial={r['Numero do medidor']}")
    print(f"  Predito:   Leitura={pred.reading} | Serial={pred.serial}")
    for b in pred.boxes:
        d = MeterOCR._digits(b.text)
        w = float(b.quad[:, 0].max() - b.quad[:, 0].min())
        h = float(b.quad[:, 1].max() - b.quad[:, 1].min())
        y = float(b.quad[:, 1].mean())
        print(f"    Box {b.field:7s}: text='{b.text}' (digits={d}) [h={h:.1f}, w={w:.1f}, y={y:.1f}, conf={b.conf:.2f}]")
    print("-" * 55)
