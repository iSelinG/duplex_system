"""阻止推理/策略改造意外改动还原快照中的训练文件。"""

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "training/__init__.py": "f5d940090a8a361d95a34554e8c6055a26677325ac95c208d407f6ba477f6171",
    "training/audit_data.py": "d03db249011b0ca346a3dff5d2371f906ee80a82271785a6fa75573124c74e75",
    "training/convert_data.py": "fe61938267ea0fd96aee4e24c910ce5a003df293a590b6684c88dc0c4b927adb",
    "training/loss.py": "2bbecf517a464ae8bc12da24b761a1c03ce5ec18c62ce7bb1cf820d11c465e76",
    "training/plugin.py": "1bda79a48710986495e1d5356a1070db2d8c59d645c1392bd29dd6290d264734",
    "training/prepare.py": "6b29c4a25938325b17946033aa08ae67150cdadf2950f63c2753e718f2ec6d4c",
    "training/README.md": "8182e082206475f7ab9c0f584f5e99e3744274ae66da9e9a3c6aaf1ef0332fcc",
    "launch_swift.sh": "dde3d7559774d7ce4e4728b95c22677034501760c63aae7f23286540de6716a1",
    "config/swift_loss.json": "79e00c8b34c6820af7b5c4e7515f8ae078014c02ea16013e86921be32a98d9ac",
    "soulx_swift/prepare.py": "37f57a58995cfcbfe4d2e1f0194d7c91f54085dff6db6db449c5031bf117af5e",
    "soulx_swift/convert_data.py": "d7734dc3a17b1cf2ae3553f183f505762e08b4e227294e67653c4909366b3359",
    "soulx_swift/audit_data.py": "e885bdae0472dae01be6da3a44e4ed8e4cbe0f705914a6420ebacaf0a37e69f0",
    "soulx_swift/plugin.py": "bc1e72550363bccc5366e25d226470fccce45feb135ed6a25717946c8cc28357",
    "soulx_swift/loss.py": "79a7f5bfbe4d9af8d8a629812829d1d645c07c23e3d030e997079c72a1967a21",
}


def test_training_bytes_remain_at_snapshot_baseline():
    for relative_path, expected in FROZEN.items():
        actual = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        assert actual == expected, relative_path
