# Training (moved, unchanged)

The training pipeline lives here; the main `soulx_swift` package now contains
inference, post-processing and evaluation only. Logic is unchanged from v6;
only relative imports were rewritten to absolute paths.

- `prepare.py`       扩表 + projector 烘焙 + 旧 checkpoint 迁移
- `convert_data.py`  原始数据 → Swift messages JSONL
- `audit_data.py`    频次 / 分组泄漏审计
- `plugin.py`        ms-swift 4.3 注册（model / template / loss）
- `loss.py`          五类 CE + 消融项（模型 forward 也引用它）

旧导入路径 `soulx_swift.prepare|convert_data|audit_data|plugin|loss` 保留为
一行 shim，训练命令无需修改：

```bash
python -m soulx_swift.prepare --help
python -m soulx_swift.convert_data --help
python -m soulx_swift.audit_data --help
bash launch_swift.sh   # --external_plugins soulx_swift/plugin.py 仍可用
```
