from pathlib import Path

import numpy as np
from scipy.io import savemat


folder = Path(__file__).resolve().parent
npz_path = folder / "quarter_car_data.npz"
mat_path = folder / "quarter_car_data.mat"

with np.load(npz_path, allow_pickle=False) as data:
    arrays = {name: data[name] for name in data.files}

savemat(mat_path, arrays)

print(f"Saved: {mat_path}")