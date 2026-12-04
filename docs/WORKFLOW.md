# Workflow — LLM chơi STS2 và thu data

## 1. LLM chơi simulation (turn-by-turn)

### Vòng lặp

```
┌─────────────────────────────────────────────────┐
│ 1. llm_play.py → in decision point (compact)    │
│ 2. LLM đọc, suy luận, chọn action               │
│ 3. llm_play.py --action N --kind combat|map     │
│    → áp 1 action, in decision tiếp theo         │
│ 4. Lặp đến khi done=true                        │
│ 5. Lưu memory entry + history file              │
└─────────────────────────────────────────────────┘
```

### Quy ước session

- 1 run = 1 file session (`sessions/llm_<char>_<goal>.json`) chứa
  `{"seed": N, "history": [[kind, action], ...]}`
- Replay-based: mỗi lần gọi script tái tạo đúng state từ seed + history
  (deterministic — cùng seed luôn cùng enemy sequence)
- **Retry cùng seed** = so sánh trực tiếp 2 lối chơi trên cùng enemy sequence
- **Đổi seed** = reroll map/encounters (né encounter khó ở seed cũ)

### Reference cho LLM khi quyết định

Nên cấp cho LLM các context sau trước session (từ data đã phân tích):

1. **Human playbook** — pattern trích từ recordings người chơi thật, vd:

```
## Human floor-2 playbook (15 fights / 774 transitions)
- 89% transitions là attack — block chỉ ~11% (lethal prevention)
- Targeting adaptive theo tình huống, không recipe cứng
- Fight kết thúc nhanh — key là DPS rate + card choice đúng tình huống
  (poison vào to, AoE vào pack)
```

2. **Card preferences** — các lá expert ưu tiên theo character/build, vd
   Silent: Footwork, Blade Dance, Noxious Fumes, Poisoned Stab...

3. **Meta lessons** — bài học từ các run thất bại, vd: strength-scaler
   trừng phạt play chậm → all-in aggression trước khi stack

### Sau mỗi run — lưu 2 thứ

1. **Memory entry** (append `llm_play_memory.md`):

```markdown
## Run N (session file) — KẾT QUẢ
- Diễn biến chính, quyết định quan trọng, chỗ chết/turn
- Bài học rút ra (cho các run sau)
```

2. **History file** — session JSON copy ra lưu trữ (đặt tên có seed + result)

## 2. Human playbook extraction (từ recordings)

Recording JSONL (poll/stream) chứa full combat states → trích pattern:

```python
# group states theo battle → diff consecutive states:
#   - enemy hp giảm = hit (target distribution: ai bị đánh nhiều nhất)
#   - player block tăng = block transition
#   - hand đổi = card played
# aggregate: block% vs attack%, first-target distribution, fight length
```

Kết quả dạng playbook (như mẫu ở mục 1) — cấp cho LLM trước khi chơi cùng
loại encounter.

## 3. BC dataset từ recording

```bash
python scripts/build_bc_combat_dataset.py \
  --recordings recordings/session1.jsonl \
  --output datasets/bc_combat.npz
```

Output npz: `obs` (N×obs_dim), `act` (N), `masks` (N×action_space) — đúng
format cho masked-CE BC training trên MaskablePPO policy.

Chú ý đã học (đừng lặp):
- Target type JSON ("AnyEnemy") vs constant ("ANY_ENEMY") — normalize trước so sánh
- Potion cần mask riêng theo belt + target_type (self vs ANY_ENEMY)
- Metric accuracy phải tính trên **masked distribution** argmax (không phải log_prob)
- Poll 1s mất intermediate states trận đánh nhanh — stream mode bắt đầy đủ
