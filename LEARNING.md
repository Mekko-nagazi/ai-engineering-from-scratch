# My AI Engineering Path
<!-- Managed by the ai-engineering-from-scratch learning skills.
     Repo: https://github.com/rohitg00/ai-engineering-from-scratch -->

## Mission
Выпустить собственный AI-продукт — построить и довести до запуска работающий
сервис на базе AI, а не просто разобраться в теории.

Что хочу построить к концу курса: пока не определился — решу по ходу курса.
Прикладная интуиция уже есть (RAG и мультиагентные системы понятны на уровне
концепции), поэтому конкретная цель, скорее всего, оформится к Фазе 11-14.

## Placement
- Date: 2026-08-06
- Score: 2/10 — Математика и статистика 0/2, Классический ML 0/2,
  Deep Learning 0/2, NLP и трансформеры 0/2, Прикладной AI 2/2
- Entry point: Phase 1 — Math Foundations
- Pace: ~10 ч/неделю

## Path
| Phase | Name | Status | Est. hours |
|-------|------|--------|------------|
| 0 | Setup & Tooling | Skip | -- |
| 1 | Math Foundations | Do | 23 |
| 2 | ML Fundamentals | Do | 21 |
| 3 | Deep Learning Core | Do | 15 |
| 4 | Computer Vision | Do | 27 |
| 5 | NLP — Foundations to Advanced | Do | 30 |
| 6 | Speech & Audio | Do | 18 |
| 7 | Transformers Deep Dive | Do | 14 |
| 8 | Generative AI | Do | 14 |
| 9 | Reinforcement Learning | Do | 13 |
| 10 | LLMs from Scratch | Do | 26 |
| 11 | LLM Engineering | Do | 17 |
| 12 | Multimodal AI | Do | 65 |
| 13 | Tools & Protocols | Do | 24.5 |
| 14 | Agent Engineering | Do | 42 |
| 15 | Autonomous Systems | Do | 20 |
| 16 | Multi-Agent & Swarms | Do | 28 |
| 17 | Infrastructure & Production | Do | 32 |
| 18 | Ethics, Safety & Alignment | Do | 31 |
| 19 | Capstone Projects | Do | 620 |

**Итого: ~1081 ч по 19 фазам** (Фаза 0 пропущена — это настройка окружения,
а не знания; вернуться к ней стоит в момент, когда упрётесь в инструменты).

## Progress log
| Date | Lesson | Quiz | Note |
|------|--------|------|------|
| 2026-08-06 | 01-math-foundations/01-linear-algebra-intuition | — (в процессе) | Vector: add, dot, magnitude, cosine_similarity. Matrix: __matmul__, поворот на 90°. Главное: dot растёт с длиной векторов, косинус нет → почему RAG использует cosine, а не dot. Баг: скопировал тело __add__ в dot. Осталось: independence/rank/projection, NumPy, квиз (3 из 5 вопросов по непройденному). |

## Review queue
<!-- /learn добавит сюда уроки, которые провалены на квизах -->

## Открытые задачи
- [ ] Доустановить окружение: `sudo apt-get update && sudo apt-get install -y python3-venv python3-pip`,
      затем `python3 -m venv .venv && .venv/bin/pip install numpy`. NumPy нужен почти для всей Фазы 1.
