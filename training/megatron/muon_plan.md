# Muon z cięciem fused macierzy (à la CMuon) dla Poziomki — plan

Branch: `muon`. Cel: optymalizator Muon w naszym Megatronie core 0.13 (Ling-patched),
z cięciem fused macierzy przed ortogonalizacją, ekspertami ortogonalizowanymi osobno
i AdamW dla reszty. Pierwsze zastosowanie: mid-trening 2B (PP8, TP1, DP1, EP1).

## 1. Co mówią prace

| praca | co robi z fused macierzami | wynik | ustawienia Muona |
|---|---|---|---|
| CMuon, arXiv 2608.02502 (DiT, obrazy) | tnie QKV na Q/K/V, SwiGLU fc1 na gate/up, AdaLN na 6; momentum na całym tensorze, cięcie po Nesterovie | ablacja: pojedyncze cięcia marginalne, wszystkie razem wyraźnie lepsze; usuwa późne plateau Muona | NS 5–6 kroków (quintic), skala 0,2·√max(m,n) per kawałek, opcjonalnie ×√N (przyspiesza start), LR = AdamW |
| Qwen3.8-Next, arXiv 2608.30320 (LLM MoE) | QKV **per głowa**, fc1 na gate/up, wzdłuż wymiaru wyjścia; skala liczona z kształtu prawdziwego operatora | per głowa: lepszy loss i benchmarki; gate/up: loss bez zmian, benchmarki trochę lepsze (bez liczb w tekście) | Nesterov μ = 0,95; NS 8 kroków Polar Express; γ = 0,2·√max(A,B); router, embedding, głowica na AdamW |
| NVIDIA, arXiv 2607.20548 (Qwen3-30B-A3B, 1T tok.) | porównanie QKV split vs fused | split: niższy loss **na początku**, po 1T tokenów identyczny | EMA β = 0,9 bez Nesterova; NS 16 kroków Polar Express (BF16); WD 0,1 rozłączny |
| arXiv 2610.37914 (małe MoE, 55M–108M aktywnych) | — | Muon na **szkielecie** (nie na routerze) podnosi nierównowagę **pierwszej warstwy MoE**: span biasu 0,084 → 0,194, najbardziej obciążony ekspert 4–7× uczciwy udział na starcie; router na AdamW tego nie naprawia (wręcz większe wahania w warmupie); gęsta warstwa 0 też nie | najsilniej pomaga **Muon z połową LR**, częściowo **4× szybszy bias** |

Wnioski dla nas:
- Cięcie QKV i gate/up jest w LLM-ach sprawdzone (Megatron upstream ma split QKV domyślnie).
  Przy 2,25B tokenów jesteśmy w reżimie „wczesnym”, gdzie NVIDIA widzi zysk z cięcia.
- Ziarnistość QKV: jedyny dowód z LLM-a (Qwen) jest za cięciem per głowa; CMuon tnie Q/K/V.
  Robimy flagę i porównujemy.
- Mnożnik ×√N z CMuon nie ma odpowiednika w LLM-ach; przy cięciu per głowa (N = 24)
  dawałby ×4,9 — domyślnie **wyłączony**, skala z kształtu każdego kawałka (jak Qwen).
- Router zostaje na AdamW (decyzja + Qwen), ale **pierwsza warstwa MoE (warstwa 1) jest
  ryzykiem** według 2610.37914 — patrz §5. Nasz routing (128 ekspertów, 8 grup, top-2 grup,
  top-32 / top-4) nie był tam testowany.

## 2. Co tniemy (kształty z DCP 2026-09-30-7; w pamięci TE: `[out, in]`)

| parametr | kształt | jednostki ortogonalizacji |
|---|---|---|
| `self_attention.linear_qkv.weight` | 3072 × 2048, wiersze: 4 grupy × [4 głowy Q (512), K (128), V (128)] | `head`: 16 × Q 128×2048 + 4 × K + 4 × V; `group`: 4 × [768×2048]; `qkv`: Q 2048×2048, K 512×2048, V 512×2048 (po rozplecieniu grup); `none`: całość |
| `self_attention.linear_proj.weight` | 2048 × 2048 | całość |
| `mlp.linear_fc1.weight` (warstwa 0, gęsta) | 4096 × 2048 | gate 2048×2048, up 2048×2048 |
| `mlp.linear_fc2.weight` (warstwa 0) | 2048 × 2048 | całość |
| `mlp.shared_experts.linear_fc1.weight` | 640 × 2048 | gate 320×2048, up 320×2048 |
| `mlp.shared_experts.linear_fc2.weight` | 2048 × 320 | całość |
| `mlp.experts.linear_fc1.weight{e}` (TEGroupedMLP, 128 parametrów) | 640 × 2048 każdy | gate i up **per ekspert** |
| `mlp.experts.linear_fc2.weight{e}` | 2048 × 320 każdy | per ekspert |
| `mlp.router.weight` | 128 × 2048 | **AdamW** |
| `embedding.word_embeddings`, `output_layer` | 32000 × 2048 | AdamW |
| normy (`*layernorm*`, `final_layernorm`, `q/k_layernorm`) | 1D | AdamW |
| `router.expert_bias` | bufor, nie parametr | bez zmian (bias balancing) |

Do potwierdzenia przy implementacji: kolejność gate/up w `linear_fc1` (Megatron `glu`:
`torch.chunk(x, 2, dim=-1)` → pierwsza połowa wyjść = gate) i dokładny układ wierszy QKV
(`attention.py`: `split_arg_list` per grupa zapytań). Test jednostkowy porównuje rozplecenie
z podziałem robionym przez forward attention.

## 3. Algorytm (per parametr Muona)

```
M ← μ·M + G                      # momentum na całym tensorze (jak CMuon i Qwen)
U ← G + μ·M                      # Nesterov
for kawałek U_i (wg specyfikacji cięcia, widoki bez kopii gdzie się da):
    O_i ← NS(U_i)                # Newton–Schulz, w FP32
    O_i ← O_i · 0.2·√max(rows_i, cols_i) [· √N, jeśli --muon-chunk-rescale]
W ← W·(1 − lr·wd) − lr·O         # weight decay rozłączny
```

- NS: domyślnie quintic, 5 kroków, (a, b, c) = (3,4445, −4,7750, 2,0315), normalizacja
  Frobeniusa, transpozycja gdy rows > cols. Opcja `--muon-ns-coeffs polar_express`
  (8 kroków jak Qwen) po wyciągnięciu współczynników z arXiv 2505.16932.
- Wsadowo: kawałki o tym samym kształcie łączone w `bmm` (128 ekspertów × 2 dla fc1,
  128 dla fc2, 16 głów Q itd.).
- Koszt: ≈ 4·K·max·min² FLOP na kawałek. Na etap PP8 (2 warstwy) ~3–4 TFLOP na krok
  w FP32 — ułamek sekundy wobec ~100 s kroku.
- Domyślnie: μ = 0,95, Nesterov, WD 0,1, LR = LR Adama (3e-4, skala RMS-matching),
  warmup jak teraz. AdamW dla reszty bez zmian (β 0,9 / 0,95, WD 0,1, ten sam LR).

## 4. Implementacja

Megatron jest w repo nieśledzony; zmiany idą jako patch jak poprawka routera:

- `training/megatron/cmuon.patch` + `apply_cmuon.sh` (+ wpis w `apply_patch.sh`).
- **Nowy plik** `megatron/core/optimizer/cmuon.py`:
  - `newton_schulz(X, steps, coeffs)` — wsadowy, FP32;
  - specyfikacje cięcia (`SplitSpec`): lista (wymiar, granice) per parametr;
  - `CMuonAdamW(torch.optim.Optimizer)` — grupy z flagą `muon: bool`; grupy Muona
    trzymają `momentum_buffer`, grupy Adama `exp_avg`/`exp_avg_sq`.
- **Tagowanie** w `optimizer/__init__.py` (`_get_param_groups`): po nazwie parametru
  przypinamy `param.cmuon_spec` (lub `None` → AdamW); klucz grupy rozszerzony o `muon`.
- **Fabryka**: `config.optimizer == 'cmuon'` → `CMuonAdamW(param_groups, ...)`, dalej
  owinięcie w `DistributedOptimizer` jak dla Adama.
- **DP = 1 z `--use-distributed-optimizer`**: po zbudowaniu `DistributedOptimizer`
  parujemy `model_float16_groups` z `shard_fp32_from_float16_groups`, przepisujemy
  `cmuon_spec` i kształt na kopię FP32 i w kroku robimy `view(kształt)`. Asercje:
  rozmiar DP = 1, kawałek obejmuje cały parametr (numel równy).
- **Flagi** (`arguments.py`): `--optimizer cmuon`, `--muon-momentum 0.95`,
  `--muon-no-nesterov`, `--muon-ns-steps 5`, `--muon-ns-coeffs {quintic,polar_express}`,
  `--muon-qkv-split {none,qkv,group,head}` (domyślnie `head`), `--muon-no-split-glu`,
  `--muon-chunk-rescale`, `--muon-lr-mult 1.0`.
- **Checkpointy**: na razie wymagamy `--no-save-optim` (jak w obecnych biegach); asercja
  w fabryce. Zapis stanu CMuona — osobno, gdy będzie potrzebne wznawianie z momentami.
- **Launcher**: `run_midtrening_2B.sh` przyjmuje `OPTIMIZER=cmuon` i `MUON_*`.

## 5. Ryzyko: pierwsza warstwa MoE

Według 2610.37914 Muon na szkielecie przesuwa wejścia routera pierwszej warstwy MoE we
wspólnym kierunku; bias balansujący długo to kompensuje. Router na AdamW tego nie
naprawia. Plan:

- **Logowanie co 10 kroków** (nowe, per warstwa MoE): span biasu (max − min `expert_bias`),
  przeciążenie = max obciążenie eksperta / uczciwy udział, oraz (warstwa 1) średni cosinus
  wejść routera w batchu. Do tensorboard/wandb.
- **Progi reakcji** (porównanie z biegiem Adama na tych samych krokach): jeśli w warstwie 1
  span lub przeciążenie wyraźnie rośnie względem Adama →
  1) `--muon-lr-mult 0.5` (najsilniejszy efekt w pracy),
  2) bias balansujący 4e-3 zamiast 1e-3.
- Zastrzeżenie: praca jest na modelach 50–2000× mniejszych i bez grupowego routingu.

## 6. Testy i eksperymenty

1. **CPU (pytest)**: ortogonalność NS (σ ≈ 1); rozplecenie QKV zgodne z podziałem
   z `attention.py` dla GQA 16/4; gate/up zgodne z `glu`; `none` = zwykły Muon;
   skala dla każdego trybu; równoważność wsadowego i pętlowego NS; maska Muon/AdamW
   obejmuje wszystkie parametry dokładnie raz.
2. **Rigga, 1 krok** (`TRAIN_ITERS=1`), Poziomka instruct: brak błędów, `Theoretical memory`
   i rzeczywista pamięć vs Adam, czas kroku optymalizatora.
3. **A/B, ~200 kroków** mid-treningu 2B, to samo ziarno i dane:
   Adam (referencja) vs CMuon `head` vs CMuon `qkv`. Porównujemy loss treningowy i
   walidacyjny, normę gradientu, spiki i metryki z §5 (warstwa 1).
4. Pełny bieg wybranym wariantem dopiero po A/B.

## 7. Otwarte

- Współczynniki Polar Express (arXiv 2505.16932) — do odczytania przed opcją `polar_express`.
- Czy mnożnik ×√N ma sens dla `qkv` (CMuon) — do sprawdzenia w A/B, jeśli `qkv` wygra.
- Muon na routerze w późnej fazie (Qwen: stabilny, bez zysku) — na razie nie.

## Źródła

- CMuon: https://arxiv.org/abs/2608.02502
- Qwen3.8-Next: https://arxiv.org/abs/2608.30320
- SOAP, Muon, and Beyond (NVIDIA): https://arxiv.org/abs/2607.20548
- Muon Makes the First MoE Layer Harder to Balance: https://arxiv.org/abs/2610.37914
- Moonlight (skala 0,2·√max): https://arxiv.org/abs/2502.16982
- Motif 3 (eksperci osobno, NS wsadowy): https://arxiv.org/abs/2608.09119
- Polar Express: https://arxiv.org/abs/2505.16932
