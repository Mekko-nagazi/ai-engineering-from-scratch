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
| 2026-08-07 | 01-math-foundations/01-linear-algebra-intuition | 2/3 | Урок закрыт. Дописал rank (Гаусс), is_linearly_independent, project, gram_schmidt, __sub__, normalize, __main__ guard. Ранги A/B/C предсказал верно (3,2,1), проекция [1,2,3] на [1,1,1] = [2,2,2] посчитал в уме. Проверено против NumPy — сходится всё. Слабые места: (1) арифметика dot — в разогреве дал 11 вместо 10 и 2 вместо 0, путал сложение с умножением; (2) мультиколлинеарность — дубль-фича даёт бесконечно много решений для весов; (3) LoRA — спутал с прунингом. Отдельно показал: наивный Gram-Schmidt на [1e8,1] теряет ортогональность (1.5e-4), numpy QR через Хаусхолдера даёт 0. Окружение: .venv + numpy 2.5.1 поставлены. |
| 2026-08-07 | 01-math-foundations/02-vectors-matrices-operations | 2/3 | Урок закрыт. Правило форм (4×3)@(3×5)=(4×5) уложено через «переходник»; bias/нейроны (не картинки) усвоено после объяснения; слою-шейп W@x+b и ре-через relu посчитал в уме точно (2,-7;2.1,-7.5;2.1,0). Написал свой Matrix: matmul, __add__ с тремя ветками (равные формы / bias-столбец / bias-строка), relu_matrix, отдельный maing. Два бага поймал сам по паттерну урока 1 (копия без правки: в __add__ нет other; ч/у массива wrong again в `other.data[0][j]` вместо `other.data[i][0]`). Бенч: 206x разница с NumPy на (256×512)@(512×64). Квиз: Q2 неверен — broadcasting ошибочно принял за GPU-распараллеливание, а это математика растягивания форм. |

## Review queue
<!-- /learn добавит сюда уроки, которые провалены на квизах -->
- [ ] `01-math-foundations/01-linear-algebra-intuition` — **LoRA и низкий ранг**.
      Спутал с прунингом. Ключ: исходная матрица замораживается целиком,
      ничего не удаляется; рядом добавляются две матрицы `4096×16` и `16×4096`,
      `W_new = W_frozen + B@A`. Ранг 16 = гипотеза, что апдейт живёт
      в 16-мерном подпространстве. Вернуться перед Фазой 11 (LLM Engineering).
- [ ] Арифметика dot product вслепую — тренировать устно на каждом уроке
      Фазы 1, пока не станет автоматизмом.
- [ ] `01-math-foundations/02-vectors-matrices-operations` — **Broadcasting**.
      Спутал с GPU-распараллеливанием. Ключ: это математика форм, а не
      железо. NumPy автоматически растягивает меньший массив (например,
      bias `(2,)`) вдоль совпадающей размерности, чтобы стало можно
      поэлементно складывать. Я сам написал эту логику руками во второй
      ветке `__add__` — `other.data[i][0]` (bias по строкам-нейронам) и
      `other.data[0][j]` (bias по колонкам). Перечитывать перед квизом Фазы 2.

## Открытые задачи
- [x] ~~Доустановить окружение~~ — `.venv` создан, numpy 2.5.1 стоит.
      Запуск: `.venv/bin/python <файл>` из корня репозитория.
- [ ] Упражнения урока 1, если захочется добить: `angle_between`,
      матрица масштабирования, поиск двух ближайших из 5 случайных 50-мерных
      векторов по косинусу.
