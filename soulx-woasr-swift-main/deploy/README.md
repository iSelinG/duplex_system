# Deployment-Only Streaming Post-Processing (`deploy/`)

> **Scope Notice**: Everything under `deploy/` and [deploy_postprocessing_optimization.md](../docs/deploy_postprocessing_optimization.md) is **deployment-only (production serving) post-processing** layered on top of unmodified 5-state inference (`soulx_swift/`).
> Core training and offline academic benchmarks (`soulx_swift/`) remain untouched. To reproduce pure offline EasyTurn evaluation on the live WebSocket service, simply disable the production silence fallback via `incomplete_timeout_max_ms=0`.

## Contents

- `ws_vad_server.py`: Single-worker NPUGraph + `StaticCache` streaming WebSocket server (`WhisperVQEncoder` FP32 `block_size=12` + `Qwen3-0.6B` BF16 + `SileroStartGate`), implementing:
  1. Unmodified 5-state `argmax` decoding with product-only `hold_ms=120` (`posthoc`, no KV rollback) and `cancel_while_voiced=True`;
  2. Prolonged-silence post-hoc FSM guard (`max_silent_nonidle_chunks=1`, `silent_complete_min_prob=0.05`): once Silero VAD confirms `>=2` consecutive wholly-silent `160ms` chunks, `nonidle` is disallowed in the effective outer state strictly along legal silent transitions (`prev == nonidle` -> `{complete, incomplete}`, `prev != nonidle` -> `idle`) while keeping `argmax` KV cache history unmodified (`posthoc`);
  3. Confidence-adaptive `incomplete` silence fallback excluding `nonidle` probability (`T_max=1500ms`, `T_min=440ms`, `p_ref=0.55`, `gamma=1.5`), strictly excluding `backchannel` pauses;
  4. Server-side automatic KV cache cleanup (`post_turn_reset_silence_ms=800`, `idle_reset_silence_ms=4000`) for persistent client connections that do not send explicit `{"type": "reset"}`.
- `ws_router.py`: Least-connections multi-worker WebSocket router (e.g., 3 workers/NPU × 4 NPUGraph slots/worker = 12 concurrent graph slots per Ascend 910B3 card).

## Quick Parameter Reference (WebSocket Query / `config` Message)

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `finalize_mode` | `argmax` | Unmodified 5-state argmax decoding for API-labeled models (`checkpoint-1370`). |
| `hold_ms` | `120` | Product-only confirmation window (`posthoc`, no KV rollback). |
| `cancel_while_voiced` | `true` | Cancel pending `complete` hold immediately while Silero reports `voiced=True`. |
| `max_silent_nonidle_chunks` | `1` | Max consecutive wholly-silent `160ms` chunks allowed to stay `nonidle` before enforcing FSM silent transitions (`-1` = disabled). |
| `silent_complete_min_prob` | `0.05` | Minimum raw `p_complete` required to select `complete` over `incomplete` when `nonidle` is suppressed on silent chunk `>= 2`. |
| `incomplete_timeout_max_ms` | `1500` | Maximum silence fallback wait (ms) when `score=0`. Pass **`0`** to disable for offline benchmarks. |
| `incomplete_timeout_min_ms` | `440` | Theoretical lower bound (`40ms ahead + 160ms block + 240ms hold`) when `score >= p_ref`. |
| `incomplete_timeout_pref` | `0.55` | Reference score mapped to `incomplete_timeout_min_ms`. |
| `incomplete_timeout_gamma` | `1.5` | Nonlinear power-curve exponent (`1.0` = linear, `>1` = protective plateau at low confidence). |
| `incomplete_timeout_exclude_nonidle` | `true` | Use `p_complete / max(1 - p_nonidle, 1e-6)` (clamped to `[0, 1]`) on native `incomplete` predictions (raw `p_complete` is used when coerced from `nonidle`). |
| `post_turn_reset_silence_ms` | `800` | Auto-clear KV cache after this much silence following `semantic_complete` (`0` = disabled). |
| `idle_reset_silence_ms` | `4000` | Auto-clear KV cache after prolonged idle/`backchannel` silence without firing `turn_complete` (`0` = disabled). |

For full design rationale, EasyTurn-zh 600-clip AUROC/Pareto evaluation, and multi-turn live timelines, see [docs/deploy_postprocessing_optimization.md](../docs/deploy_postprocessing_optimization.md).
