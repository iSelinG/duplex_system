"""旧导入路径兼容层；实现位于 evaluation.prepare_easyturn_archive。"""
from evaluation.prepare_easyturn_archive import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("evaluation.prepare_easyturn_archive", run_name="__main__")
