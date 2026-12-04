# STS2 LLM Play — bộ công cụ cho LLM chơi Slay the Spire 2

Repo này chứa **harness cho LLM chơi Slay the Spire 2 turn-by-turn**: đọc state
trò chơi ở dạng compact, quyết định action, lưu session — dùng cho thử nghiệm
LLM-play, thu data, và phân tích lối chơi.

Hai "mặt trận":

| Mặt trận | Công cụ | Game chạy ở đâu |
|---|---|---|
| **Simulation** (Python sim — vendor sts2_env) | `scripts/llm_play.py` | Trong Python, qua `StrategicEnv` — nhanh, rẻ token |
| **Game thật** (Steam STS2 + mod MCP) | `scripts/record_mcp_state.py` + MCP API | Game thật qua mod `STS2_MCP` (port 15526) |

## Yêu cầu

- **Repo chính `sts2-hrl-agent`** (chứa sim Python `sts2_env` trong `vendor/`
  + package `sts2_hrl` + venv đã setup). Repo này đặt **cạnh** repo chính:

```
D:\
├── sts2-hrl-agent/    ← repo chính (sim + vendor + venv)
└── sts2-llm-play/     ← repo này
```

- Hoặc đặt chỗ khác + set env `STS2_HRL_ROOT` trỏ tới repo chính.
- Chạy bằng **venv của repo chính**: `D:\sts2-hrl-agent\.venv\Scripts\python.exe`
  (venv đó đã có sts2_env, torch, sb3 — repo này không cần venv riêng).

## Quickstart — LLM chơi 1 run trong simulation

```bash
# 1. Bắt đầu session mới (in ra decision point đầu tiên)
D:\sts2-hrl-agent\.venv\Scripts\python.exe scripts/llm_play.py \
  --seed 4000050 --session sessions/llm_silent_a0.json --new --character Silent

# 2. LLM đọc state, quyết định, apply action:
D:\sts2-hrl-agent\.venv\Scripts\python.exe scripts/llm_play.py \
  --session sessions/llm_silent_a0.json --action 11 --kind combat

# 3. Lặp bước 2 cho đến khi run xong (done=true) — rồi lưu memory/history
```

Mỗi lần gọi = áp **1 action** rồi in ra decision point tiếp theo dạng compact
(hand/enemies/intents/map+node types/deck). Session lưu dạng replayable
history JSON — cùng seed luôn tái tạo đúng state.

### Format decision point

```
hp 70/70 block 0 energy 3/3 round 1            ← combat: player state
  hand[0] STRIKE_SILENT cost1 ATTACK dmg 6      ← lá trong tay (index + stats)
  enemy[0] 0 hp 11/11 intent ['ATTACK:4x1']     ← enemies (hp + intent)
valid combat actions: [0, 3, 11, 16, ...]       ← các action hợp lệ
KIND combat | history_len=1                     ← loại decision cần đưa
```

Action indices theo encoding của sim (`sts2_env.gym_env.action_space`):
`0` = end turn, `1+i` = chơi lá tay i (self/all-target),
`1+10+i*5+j` = lá i vào enemy j, `61+` = potion.

## Record game thật (Steam STS2 + mod MCP)

```bash
# Poll mode (1s/lần) — tương thích mọi build mod:
python scripts/record_mcp_state.py --output recordings/session1.jsonl

# Stream mode (event-driven long-poll) — bắt MỌI transition kể cả trận boss
# đánh nhanh (yêu cầu mod build có endpoint /api/v1/wait_state):
python scripts/record_mcp_state.py --stream --output recordings/session1.jsonl
```

Data record dùng cho: BC dataset (`scripts/build_bc_combat_dataset.py`),
phân tích lối chơi, playbook extraction. Xem `docs/WORKFLOW.md`.

## Cấu trúc

```
scripts/
├── llm_play.py                  # harness LLM chơi simulation turn-by-turn
├── record_mcp_state.py          # recorder game thật (poll + stream) — stdlib only
└── build_bc_combat_dataset.py   # recording JSONL → BC dataset (obs/action/mask)
templates/
├── llm_play_memory_template.md  # template memory file (mỗi run 1 entry)
docs/
├── WORKFLOW.md                  # quy trình LLM-play + human-playbook extraction
└── MCP_API.md                   # endpoints của mod STS2_MCP
sessions/, recordings/          # (gitignored) session + recording data
```

## Liên quan

- Repo chính: `sts2-hrl-agent` — PPO training, BC training, datasets, docs
  nghiên cứu đầy đủ (PROGRESS.md)
- Mod `STS2_MCP` (Gennadiyev/STS2MCP) — bridge API cho game thật; bản dùng
  kèm repo này đã migrate lên game v0.113.1 + streaming `wait_state`
