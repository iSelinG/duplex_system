"""旧导入路径兼容层；实现位于 runtime.vad_start。"""
from runtime.vad_start import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("runtime.vad_start", run_name="__main__")
