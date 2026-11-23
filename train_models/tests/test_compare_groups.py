# Kiểm thử analysis/compare_groups.py: hai cấu hình giống nhau cho Δ = 0; Δ macro 14 nhãn và CI trùng analysis/compare_clis.py trên cùng mẫu bootstrap;
# Δ nhóm bằng trung bình Δ AUROC các nhãn của nhóm.
# Không cần GPU. WSL2: conda activate mamba-t29 && python tests/test_compare_groups.py

# Khai báo utilities
import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Khai báo thư viện
import traceback

import numpy as np

from analysis.compare_clis import paired_group_bootstrap
from analysis.compare_groups import RADIOGRAPHIC_GROUPS, paired_radiographic_bootstrap
from utilities.statistics import auroc_per_class

CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis", "Hernia",
           "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]


def data(seed = 0, images = 600):
    rng = np.random.default_rng(seed)
    targets = (rng.random((images, len(CLASSES))) < 0.2).astype(np.float64)
    a = np.clip(targets * 0.3 + rng.random(targets.shape) * 0.7, 0, 1)
    b = np.clip(targets * 0.2 + rng.random(targets.shape) * 0.8, 0, 1)
    patients = rng.integers(0, images // 3, images)
    return targets, a, b, patients


def test_identical_is_zero():
    targets, a, _, patients = data()
    result = paired_radiographic_bootstrap(targets, a, a, patients, CLASSES, bootstrap_iteration = 50, seed = 0, alpha = 0.05)
    assert all(value["difference"] == 0 and value["ci_low"] == 0 and value["ci_high"] == 0 for value in result.values())


def test_matches_compare_clis_and_group_means():
    targets, a, b, patients = data(1)
    ours = paired_radiographic_bootstrap(targets, a, b, patients, CLASSES, bootstrap_iteration = 100, seed = 0, alpha = 0.05)
    theirs, _ = paired_group_bootstrap(targets, a, b, patients, CLASSES, bootstrap_iteration = 100, seed = 0, alpha = 0.05)
    for key in ("difference", "ci_low", "ci_high"):
        assert np.isclose(ours["macro_14"][key], theirs["macro_14"][key]), key
    delta = auroc_per_class(targets, a) - auroc_per_class(targets, b)
    for name, members in RADIOGRAPHIC_GROUPS.items():
        assert np.isclose(ours[f"group_{name}"]["difference"], delta[[CLASSES.index(c) for c in members]].mean()), name
    assert sorted(c for members in RADIOGRAPHIC_GROUPS.values() for c in members) == sorted(CLASSES)
    assert all(ours[f"group_{name}"]["p_two_sided_holm"] >= ours[f"group_{name}"]["p_two_sided"] for name in RADIOGRAPHIC_GROUPS)


if __name__ == "__main__":
    tests = [(name, value) for name, value in list(globals().items()) if name.startswith("test_")]
    failed = []
    for name, test in tests:
        try:
            test()
            print(f"[ĐẠT] {name}", flush = True)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[LỖI] {name}", flush = True)
    print(f"\n{len(failed)} lỗi trên {len(tests)} kiểm thử" + (f": {failed}" if failed else ""))
    sys.exit(1 if failed else 0)
