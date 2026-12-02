"""旧导入路径兼容层；实现位于 evaluation.turn_diagnostics。"""
from evaluation.turn_diagnostics import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("evaluation.turn_diagnostics", run_name="__main__")
