"""旧导入路径兼容层；实现位于 runtime.infer_wav。"""
from runtime.infer_wav import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("runtime.infer_wav", run_name="__main__")
