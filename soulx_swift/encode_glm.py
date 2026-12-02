"""旧导入路径兼容层；实现位于 runtime.encode_glm。"""
from runtime.encode_glm import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    runpy.run_module("runtime.encode_glm", run_name="__main__")
