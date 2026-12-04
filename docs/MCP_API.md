# STS2 MCP API — mod bridge (port 15526)

Mod `STS2_MCP` chạy trong game (Steam STS2, bật mods trong settings), mở
HTTP server tại `http://localhost:15526`.

## Endpoints

### GET /api/v1/singleplayer
Full game state (in-run: combat/map/reward/event...; ngoài run: menu).
Đây là endpoint chính cho turn-by-turn play.

### POST /api/v1/singleplayer
Body: `{"action": "<name>", ...params}` — thực hiện action trong game.

Các action chính (đầy đủ trong source mod, `McpMod.Actions.cs`):
- `combat_select_card` / `combat_confirm_selection` — chọn lá trong combat
- `end_turn` — kết thúc turn
- `discard_potion`, shop purchases...
- `choose_map_node`, `claim_reward`, `choose_rest_option`, `choose_event_option`
- `confirm_selection`, `cancel_selection`, `skip_relic_selection`
- `continue`, `abandon_run`, `advance_dialogue`

### GET /api/v1/wait_state?hash=<hex>
**Long-poll** — block tối đa 30s, trả `{"hash": "...", "state": {...}}` ngay
khi state khác `hash` (heartbeat "no change" nếu hết 30s không đổi).

Dùng cho **event-driven recording**: bắt mọi transition đúng thứ tự, kể cả
các play nhanh trong trận boss dài (poll 1s bỏ sót những state này).
Mod build cần có endpoint này (streaming patch — xem patches/ ở repo chính).

### GET /api/v1/profile · /api/v1/profiles · /api/v1/compendium · GET /api/v1/wiki?query=
Metadata profile, bộ sưu tập, run history (cap 20 files), wiki search.

## Lưu ý

- Server bind **localhost** — record từ máy khác cần SSH tunnel
- Mod **không đụng gameplay** (`affects_gameplay: false`) — chỉ bridge state/action
- **Modded mode** dùng thư mục profile riêng (`modded/`) — tách khỏi save thường
- Game update lớn có thể vỡ API — re-decompile + build lại từ source
  (bản migrate v0.113.1 + patch: xem repo chính `patches/`)
