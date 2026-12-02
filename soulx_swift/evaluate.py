"""旧导入路径兼容层；实现位于 evaluation.evaluate。"""
from evaluation.evaluate import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("evaluation.evaluate", run_name="__main__")
