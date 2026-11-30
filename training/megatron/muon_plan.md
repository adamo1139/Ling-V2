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

## 2. Podział wag Poziomki

Jedynym trybem QKV jest `head`. W lokalnym `attention.py` każda z czterech grup GQA
ma kolejno cztery głowy Q, jedną K i jedną V. Każda głowa zajmuje 128 kolejnych wierszy.
Dla wag zapisanych jako `[out, in]` i TP1 podział aktualizacji QKV to
`U.view(24, 128, 2048)`. W SwiGLU pierwsza połowa wierszy FC1 odpowiada gate,
a druga up. W obu przypadkach widok zachowuje kolejność wierszy.

`cmuon_rows` to liczba wierszy jednej macierzy podawanej do ortogonalizacji.
Każda waga Muona ma ten atrybut, także przy aktualizacji całej macierzy.
Brak atrybutu oznacza AdamW.

Tagowanie dopasowuje pełną nazwę parametru na końcu nazwy modułu: `….linear_qkv.weight`,
`….linear_fc1.weight`, `….linear_fc2.weight`, `….linear_proj.weight` oraz wagi ekspertów
`….linear_fc1.weight<e>` / `….linear_fc2.weight<e>` (cyfry na końcu). Fused normy obok
tych wag (`linear_qkv.layer_norm_weight`, `linear_fc1.layer_norm_weight`) są 1D i nie mogą
trafić do Muona — dopasowanie po fragmencie `linear_fc1` byłoby błędem. Dodatkowo każda
otagowana waga musi być 2D, a `rows % cmuon_rows == 0` (asercja przy tagowaniu).

| Parametr | Kształt w DCP 2026-09-30-7 | `cmuon_rows` |
|---|---|---|
| `self_attention.linear_qkv.weight` | 3072 × 2048 | 128 (wymiar głowy z konfiguracji) |
| `self_attention.linear_proj.weight` | 2048 × 2048 | 2048 (całość) |
| `mlp.linear_fc1.weight` | 4096 × 2048 | 2048 (gate/up) |
| `mlp.linear_fc2.weight` | 2048 × 2048 | 2048 (całość) |
| `mlp.shared_experts.linear_fc1.weight`, `mlp.experts.linear_fc1.weight{e}` | 640 × 2048 każdy | 320 (gate/up) |
| `mlp.shared_experts.linear_fc2.weight`, `mlp.experts.linear_fc2.weight{e}` | 2048 × 320 każdy | 2048 (całość) |
| Router, embedding, głowica wyjściowa, normy | różne | brak (AdamW) |

`router.expert_bias` jest buforem aktualizowanym przez mechanizm równoważenia ekspertów.

## 3. Krok optymalizatora

Dla parametru Muona z gradientem `G` inicjalizujemy bufor momentum zerami przy pierwszym kroku.
Obliczenia wykonujemy w FP32. `lr` i `wd` pochodzą z bieżącej grupy Megatrona.

```
M ← 0.95·M + G
U ← G + 0.95·M
X ← U.view(-1, cmuon_rows, W.shape[1])
O ← newton_schulz(X) · 0.2·√max(cmuon_rows, W.shape[1])
W ← (1 − lr·wd)·W − lr·O.reshape_as(W)
```

Newton–Schulz normalizuje każdą macierz jej własną normą Frobeniusa (zero daje zero).
Jeżeli macierz ma więcej wierszy niż kolumn, transponujemy ją na czas iteracji.
Wykonujemy pięć iteracji `A = X @ Xᵀ`, `X = a·X + (b·A + c·A@A) @ X`,
z ustalonymi współczynnikami `(3.4445, -4.7750, 2.0315)`. Transpozycje i iloczyny
działają na dwóch ostatnich wymiarach.

W kroku grupujemy wszystkie parametry Muona z gradientem po `(kształt, cmuon_rows)`,
w obrębie jednej instancji optymalizatora, niezależnie od warstwy i grupy hiperparametrów Megatrona. Każda taka grupa to jeden
`torch.stack` kawałków i jedno wsadowe NS; wynik rozdzielamy z powrotem na parametry
w kolejności stosu, a aktualizację każdego parametru liczymy z `lr` i `wd` jego własnej
grupy. Nie potrzebujemy list ekspertów per warstwa.

Na etapie PP8 (2 warstwy MoE) największa grupa to FC1 ekspertów: 2 × 128 × 2 = 512
macierzy 320 × 2048, ~1,3 GB wejścia FP32 (FC2: 256 macierzy 2048 × 320, ~0,7 GB).
Szczyt obejmuje również wyniki i bufory robocze NS. Mierzymy go na Rigdze.

## 4. Integracja

- Moduł `training/megatron/cmuon.py` zawiera `CMuonAdamW` i wsadowy Newton–Schulz.
  Zależy tylko od PyTorch. Wybór ścieżki następuje dla każdego parametru według
  `cmuon_rows`. AdamW korzysta z ustawień grupy, w tym LR z harmonogramu, bet,
  epsilon i weight decay. Obie ścieżki pomijają parametry z `grad is None`.
- Zmiany w lokalnym Megatronie dystrybuujemy jako `training/megatron/cmuon.patch`
  z `apply_cmuon.sh` i wpisem w `apply_patch.sh`. Dodajemy wybór `--optimizer cmuon`.
  Podczas przejścia po nazwanych parametrach oznaczamy wagi z tabeli według reguły
  dopasowania z §2. Grupy hiperparametrów Megatrona zostają bez zmian.
- Fabryka importuje `CMuonAdamW` przy wyborze `cmuon`. Dla BF16 korzystamy
  z `Float16OptimizerWithFloat16Params`. Przy tworzeniu kopii FP32
  (`optimizer.py`, obok `copy_tensor_model_parallel_attributes`) przenosimy `cmuon_rows`.
  Optymalizator widzi wyłącznie kopie FP32 i sam grupuje je po kształcie w każdym kroku.
- Launcher `run_midtrening_2B.sh` dla `OPTIMIZER=cmuon` dodaje
  `training/megatron` do `PYTHONPATH` i przekazuje `--optimizer cmuon`.
  Dotychczasowa ścieżka Adama korzysta z `--use-distributed-optimizer`.
  Zachowujemy ustawienia LR, warmupu i weight decay launchera oraz zapis samych wag
  (`--no-save-optim`, start z `--no-load-optim`).

## 5. Weryfikacja wdrożenia

1. Na CPU porównać wsadowy NS z pięcioma iteracjami referencyjnymi liczonymi osobno
   dla każdej macierzy. Uwzględnić obie orientacje, różne normy, macierz zerową
   i niepełny rząd.
2. Sprawdzić podział i złożenie aktualizacji dla QKV, FC1 i całej macierzy. Dla QKV
   sprawdzić `rows == (num_heads + 2 * num_query_groups) * head_dim` przy TP1.
   Nadać kawałkom i ekspertom rozróżnialne wartości i sprawdzić ich pozycje po zapisie.
3. Sprawdzić przypisanie każdego trenowalnego parametru do algorytmu z tabeli,
   także po przejściu na kopie FP32. W szczególności `*.layer_norm_weight`, normy
   i `router.weight` muszą trafić do AdamW. Grupowanie po `(kształt, cmuon_rows)`
   musi zwrócić każdemu parametrowi jego własny kawałek wyniku. Porównać dwukrokową aktualizację grupy mieszanej
   z osobną referencją Muona i `torch.optim.AdamW`. Dwie macierze Muona o tym samym
   kształcie i `cmuon_rows` muszą otrzymać aktualizacje zgodne z różnymi `lr` i `wd`
   ich grup także po zmianie wartości przez harmonogram.
4. Na Rigdze uruchomić `OPTIMIZER=cmuon TRAIN_ITERS=1` z checkpointu instruct
   i osobnym katalogiem zapisu. Przy starcie wypisać nazwy i kształty parametrów
   jednej warstwy MoE i potwierdzić nazwy wag ekspertów TE (`linear_fc1.weight0…127`,
   640 × 2048) — lokalnie bez Transformer Engine nie dało się tego sprawdzić. Sprawdzić aktualizację obu rodzajów wag, zapis checkpointu
   i szczyt pamięci na każdym ranku PP8. Czas optymalizatora zmierzyć po rozgrzaniu GPU.

## Źródła

- CMuon: https://arxiv.org/abs/2608.02502
- Qwen3.8-Next: https://arxiv.org/abs/2608.30320
- SOAP, Muon, and Beyond (NVIDIA): https://arxiv.org/abs/2607.20548
- Moonlight (skala 0,2·√max): https://arxiv.org/abs/2502.16982
- Motif 3 (eksperci osobno, NS wsadowy): https://arxiv.org/abs/2608.09119
- Polar Express: https://arxiv.org/abs/2505.16932
