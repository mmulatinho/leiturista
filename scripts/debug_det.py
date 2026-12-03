import os
os.environ["LEITURISTA_FOTOS_DIR"] = "data/FotosNeoenergia"
from leiturista import det
import pandas as pd
from leiturista.det import load_det_torch, evaluate_det

df = pd.read_csv("data/distribuidora_amr/boxes_visor.csv")
va = df[df.split=="valid"].reset_index(drop=True)
print("n va", len(va))
base = load_det_torch().eval()
try:
    print(evaluate_det(base, va))
except Exception as e:
    import traceback
    traceback.print_exc()
