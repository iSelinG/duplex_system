"""训练代理目标和推理共享的阈值定义。"""
from dataclasses import dataclass

CUTS = (.6, .8, .95)
THRESHOLD = CUTS[1]


@dataclass(frozen=True)
class Confirmation:
    """单块、连续两块、连续三块或按本块置信度动态确认。"""
    mode: str = "1"
    threshold: float = THRESHOLD

    def __post_init__(self):
        if self.mode not in ("1", "2", "3", "dyn") or not 0 <= self.threshold <= 1:
            raise ValueError("无效的插话确认规则")
        if self.mode == "dyn" and self.threshold != THRESHOLD:
            raise ValueError("动态确认固定使用 0.60/0.80/0.95")

    def advance(self, age, score, eligible):
        """失去资格立即清零。返回连续计数、当前是否确认。"""
        if not eligible:
            return 0, False
        if self.mode == "dyn":
            level = sum(bool(score >= cut) for cut in CUTS)
        else:
            level = 4 - int(self.mode) if score >= self.threshold else 0
        if not level:
            return 0, False
        return min(2, age + 1), age + level >= 3
