# LLM Play Memory — template

Mỗi run chơi xong → append 1 entry vào `llm_play_memory.md` theo format này.

```markdown
## Run N (session file, seed S) — KẾT QUẢ

- **Chết/thắng ở**: floor X, killed_by ENCOUNTER.Y / WIN
- **Build lúc chết**: deck size, cards chính trên tay
- **Diễn biến**: quyết định quan trọng, turn nào sai, turn nào đúng
- **Bài học**: (1) ... (2) ... — áp dụng cho run sau
- **Tham khảo đã dùng**: human playbook / PPO pattern / meta lessons
```

## Đã học (chỉnh dần theo data)

### Strength-scaler (buff STR +7/lượt, đòn scale theo STR)
- Trừng phạt play chậm — all-in aggression TRƯỚC khi stack
- Potion damage dùng ở BUFF-turn (turn free, không bị đánh)
- HP buffer < 15 vs đòn 18+ = bắt buộc full-block + chờ draw attack

### Human floor-2 playbook (mẫu playbook extraction)
- 89% transitions attack / 11% block — RACE là chính
- Targeting adaptive (focus con to/nguy hiểm), không recipe cứng
- Fight ngắn = chip ít — key là DPS rate + lá đúng tình huống

### Silent card preferences (human ladder A0-A10)
- Ưu tiên: Footwork, Blade Dance, Noxious Fumes, Poisoned Stab,
  Deadly Poison, Infinite Blades, Cloak and Dagger, Afterimage
- Pick rate ~72-76%, skip khi hand full block
