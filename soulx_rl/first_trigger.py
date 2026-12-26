"""事件分数由首个 nonidle 决定，去掉结果已确定之后的梯度。"""


def credit_positions(event, result):
    """未触发保留整个判定窗，触发时保留从窗口开始到首个 N（含）的前缀。"""
    first = result["first"]
    return [b for b in event.window if first is None or b <= first]
