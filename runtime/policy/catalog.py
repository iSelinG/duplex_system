"""UI 与服务共享的可执行策略目录；这里只列有真实执行路径的开关。"""

from __future__ import annotations

from .config import DEFAULT, FSM_5CLASS, OLD_FSM_TABLE


# 来源指设计依据，不宣称各实现逐行照搬。无法在参考工程中对应的规则标为本工程。
ORIGINS = (
    ("runtime.score.complete_bias", "本工程 woASR 旧版推理；docs/refactor_plan.md 的 S01"),
    ("runtime.score.conditional_bias_gate", "本工程条件加分实验；docs/refactor_plan.md 的 S02"),
    ("runtime.score.fsm.minimal", "本工程 woASR 旧版简化约束；docs/refactor_plan.md 的 S03"),
    ("runtime.score.fsm.table", "StreamingStateModel/runtime/infer.py 的 _ALLOWED_NEXT_STATES；五态表是本工程扩展"),
    ("runtime.score.confidence_correction", "StreamingStateModel/runtime/infer.py 的状态置信度修正思路"),
    ("runtime.block.nonidle_to_idle_verdict", "本工程 woASR 旧版推理；docs/refactor_plan.md 的 S06"),
    ("runtime.block.mistake_correction", "SoulX-Duplug-main/service/model.py 的无文本增量修正思路"),
    ("runtime.block.raw_complete_gate", "本工程 woASR 旧版推理；docs/refactor_plan.md 的 S07"),
    ("runtime.block.force_first_nonidle", "StreamingStateModel/runtime/infer.py 的段首保护思路"),
    ("runtime.block.unknown_state", "本工程异常分数兜底"),
    ("runtime.events.hold_", "本工程 woASR 旧版确认窗；docs/refactor_plan.md 的 S08"),
    ("runtime.events.reset_on_candidate", "本工程候选后的模型轮次处理"),
    ("runtime.events.cancel_feedback", "本工程 woASR 旧版撤回反馈；docs/refactor_plan.md 的 S13"),
    ("runtime.events.cancel.while_voiced", "StreamingStateModel/runtime/infer.py 的语音恢复撤回思路"),
    ("runtime.events.incomplete_wait", "SoulX-Duplug-main/service/model.py 的等待续说规则"),
    ("runtime.events.backchannel", "SoulX-Duplug-main/service/model.py 的附和态处理"),
    ("runtime.events.start_guard", "StreamingStateModel/runtime/infer.py 的起点保护思路"),
    ("runtime.events.always_idle", "StreamingStateModel/runtime/infer.py 的静音段处理思路"),
    ("runtime.events.round_resume", "StreamingStateModel/runtime/infer.py 的续说恢复思路"),
    ("runtime.events.force_idle_reset", "StreamingStateModel/runtime/infer.py 的长静音重置思路"),
    ("runtime.events.history_reset", "SoulX-Duplug-main/service/model.py 的长历史清理思路"),
    ("runtime.events.far_field_reset", "SoulX-Duplug-main/service/model.py 的低能量误判重置思路"),
    ("runtime.events.single_round", "本工程单轮评测入口规则"),
)


def _entry(group, name, path, description, *, values=None, depends=None, service_available=True):
    node = DEFAULT
    for part in path.split("."):
        node = node[part]
    return {
        "group": group,
        "name": name,
        "path": path,
        "description": description,
        "origin": next((origin for prefix, origin in ORIGINS if path.startswith(prefix)), "本工程配置项；对应实现见 runtime/policy"),
        "default": node,
        "values": values,
        "depends_on": depends,
        "service_available": service_available,
    }


STRATEGIES = [
    _entry("分数与解码", "调整结束分数", "runtime.score.complete_bias.enabled", "开启后，在选五态之前调整 complete 分数。"),
    _entry("分数与解码", "结束分数调整量", "runtime.score.complete_bias.value", "正值更容易选 complete，负值更难；0 不改变分数。"),
    _entry("分数与解码", "限制弱证据加分", "runtime.score.conditional_bias_gate.enabled", "原始 complete 概率过低时，限制正向加分。"),
    _entry("分数与解码", "加分所需概率", "runtime.score.conditional_bias_gate.min_raw_complete_prob", "设置原始 complete 概率下限，范围 0–1。"),
    _entry("分数与解码", "简化状态转移约束", "runtime.score.fsm.minimal.enabled", "段首或上一块为 idle/complete 时，不让本块直接选 complete；不能与表格约束同时开启。"),
    _entry("分数与解码", "表格状态转移约束", "runtime.score.fsm.table.enabled", "按上一块状态限制本块可选的五态；不能与简化约束同时开启。"),
    _entry("分数与解码", "允许的状态转移表", "runtime.score.fsm.table.allowed", "Streaming 参考原表不允许 nonidle→backchannel；实验扩展表允许。保存的是完整转移表。", values=["old", "five_class"]),
    _entry("分数与解码", "置信度修正", "runtime.score.confidence_correction.enabled", "弱 complete/idle 回退到 nonidle。"),
    _entry("分数与解码", "弱 Idle 阈值", "runtime.score.confidence_correction.idle_max_prob", "非 speaking 的 idle 概率不高于此值时回退。"),
    _entry("分数与解码", "弱 Complete 阈值", "runtime.score.confidence_correction.complete_max_prob", "speaking 的 complete 概率不高于此值时回退。"),
    _entry("块级状态", "说话中突然静音的裁决", "runtime.block.nonidle_to_idle_verdict.enabled", "上一块 nonidle、本块选 idle 时，比较 complete/incomplete 分数，可能改判为结束或等待。"),
    _entry("块级状态", "过长 Nonidle 修正", "runtime.block.mistake_correction.enabled", "连续 nonidle 达到步数且缺少文本证据时，强制选 complete/incomplete；可能误结束。"),
    _entry("块级状态", "连续步数", "runtime.block.mistake_correction.max_mistake_num", "连续 nonidle 触发步数。"),
    _entry("块级状态", "原始 Complete 门", "runtime.block.raw_complete_gate.enabled", "弱原始 complete 降级 nonidle。"),
    _entry("块级状态", "原始 Complete 阈值", "runtime.block.raw_complete_gate.max_raw_complete_prob", "原始 complete 概率上限。"),
    _entry("块级状态", "首块 Nonidle 保护", "runtime.block.force_first_nonidle.enabled", "段首 idle 在允许时修成 nonidle。"),
    _entry("块级状态", "非法分数回退", "runtime.block.unknown_state.enabled", "所有候选分数无效时回退到指定状态。"),
    _entry("端点与时序", "结束确认等待时间", "runtime.events.hold_ms", "出现 complete 后先等待多少毫秒再确认；0 表示不额外等待。"),
    _entry("端点与时序", "确认窗作用域", "runtime.events.hold_scope", "round 或 posthoc。", values=["round", "posthoc"]),
    _entry("端点与时序", "候选后重置", "runtime.events.reset_on_candidate", "Complete 候选产生后立即结束模型轮次，要求 posthoc。"),
    _entry("端点与时序", "撤回反馈", "runtime.events.cancel_feedback.state", "撤回候选后回灌到模型的状态；posthoc 只能用 none。", values=["none", "incomplete", "nonidle"]),
    _entry("端点与时序", "语音持续时撤回", "runtime.events.cancel.while_voiced", "确认窗内持续有语音时撤回候选。", depends="VAD 观察", service_available=False),
    _entry("端点与时序", "未说完后的静音等待", "runtime.events.incomplete_wait.enabled", "出现 incomplete 后继续听；后续连续 idle 达到阈值才给出等待结束提示。"),
    _entry("端点与时序", "等待模式", "runtime.events.incomplete_wait.mode", "达到阈值后的事件。", values=["speak", "timeout"]),
    _entry("端点与时序", "等待块数", "runtime.events.incomplete_wait.max_idle_blocks", "连续 Idle 达到此数触发等待超时。"),
    _entry("端点与时序", "Backchannel 规则", "runtime.events.backchannel.enabled", "调整等待计数，必要时重置轮次。"),
    _entry("端点与时序", "起点保护", "runtime.events.start_guard.enabled", "段首 Idle 改 Nonidle。"),
    _entry("端点与时序", "VAD 全 Idle 结束", "runtime.events.always_idle.enabled", "VAD 结束且整段 Idle 时结束段。", depends="VAD 观察", service_available=False),
    _entry("端点与时序", "确认后续说撤回", "runtime.events.round_resume.enabled", "确认后指定窗口内恢复说话则回滚。", depends="VAD 观察", service_available=False),
    _entry("端点与重置", "长 Idle 强制重置", "runtime.events.force_idle_reset.enabled", "连续 Idle 达到阈值时清理模型轮次。"),
    _entry("端点与重置", "长历史重置", "runtime.events.history_reset.enabled", "满足计数和状态条件时清理模型轮次。"),
    _entry("端点与重置", "低能量误说话重置", "runtime.events.far_field_reset.enabled", "音频能量很低而模型仍判 nonidle 时清理当前轮次。", depends="RMS；可附加 VAD 条件"),
    _entry("端点与重置", "低能量 RMS 阈值", "runtime.events.far_field_reset.rms_threshold", "当前 160 ms 音频的均方根低于该阈值触发。"),
    _entry("端点与重置", "低能量需无声学语音", "runtime.events.far_field_reset.require_no_speech", "服务未接声学 VAD；使用本规则前应关闭此条件。", depends="VAD 观察", service_available=False),
    _entry("端点与重置", "单轮模式", "runtime.events.single_round.enabled", "确认 complete/incomplete 后结束当前段。"),
]


def catalog():
    return {"strategies": STRATEGIES, "fsm_tables": {"old": OLD_FSM_TABLE, "five_class": FSM_5CLASS}, "fsm_table_origins": {
        "old": "StreamingStateModel/StreamingStateModel/runtime/infer.py::_ALLOWED_NEXT_STATES",
        "five_class": "本工程在 Streaming 转移表基础上增加 nonidle → backchannel 的实验扩展",
    }, "fixed_fields": [
        "candidate / confirm / rollback 核心行为固定开启；当前运行时不支持关闭。",
        "KV 异常修复、音频边界跳过、IO 重采样只是旧配置字段，当前服务没有相应执行路径，修改会被拒绝。",
        "依赖外部声学 VAD 事件的规则保留在核心库用于离线实验；当前 WebSocket 服务没有该事件输入，不能在工作台开启。",
    ]}


def validate_serving_policy(policy):
    """拒绝当前服务未提供证据的规则，避免保存了开关却没有行为变化。"""
    events = policy["runtime"]["events"]
    unsupported = (
        ("cancel.while_voiced", events["cancel"]["while_voiced"]),
        ("always_idle", events["always_idle"]["enabled"]),
        ("round_resume", events["round_resume"]["enabled"]),
    )
    for name, enabled in unsupported:
        if enabled:
            raise ValueError(f"{name} requires acoustic VAD events; current WebSocket service has no such input")
    far = events["far_field_reset"]
    if far["enabled"] and far["require_no_speech"]:
        raise ValueError("far_field_reset requires require_no_speech=false until acoustic VAD events are connected")
