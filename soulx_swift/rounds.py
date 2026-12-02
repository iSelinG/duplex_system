"""旧导入路径兼容层；实现位于 runtime.rounds。"""
from runtime.rounds import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("runtime.rounds", run_name="__main__")
