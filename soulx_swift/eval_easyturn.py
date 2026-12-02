"""旧导入路径兼容层；实现位于 evaluation.eval_easyturn。"""
from evaluation.eval_easyturn import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("evaluation.eval_easyturn", run_name="__main__")
