"""运行时兼容工具；保持 Python 3.10 的严格 zip 语义。"""

from itertools import zip_longest


def strict_zip(*iterables, strict=True):
    marker = object()
    for row in zip_longest(*iterables, fillvalue=marker):
        if any(value is marker for value in row):
            raise ValueError('zip() argument lengths differ')
        yield row
