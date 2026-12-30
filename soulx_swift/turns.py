"""旧入口兼容层。块级规则和有状态的事件处理分别维护。"""
from .policy.core import *
from .policy.events import StateStream, replay, drive_stream, block_event_ms
