"""旧导入路径兼容层；实现位于 runtime.block_clock。"""
from runtime.block_clock import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("runtime.block_clock", run_name="__main__")
