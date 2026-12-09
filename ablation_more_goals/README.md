# Ablation se třemi cíli (interest a kompetence)

V původní simulaci je jen jeden cíl, takže výběr cíle podle interestu ani kompetence nemá co rozhodovat. Tato složka přidává **tři cíle (A, B, C)** a porovnává plný engine s variantami `no_interest` a `no_competence`. Původní `ablation/` zůstává beze změny.

## Spuštění (z kořenové složky repozitáře)

```bash
# 1) vizuálně: okno MuJoCo, cíle jako barevné koule (vybraný cíl je větší a označený *)
python ablation_more_goals/engine_mg.py --variant full --seed 0 --out ablation_more_goals/render_test --render --set epochs=40 change_epoch=20

# 2) rychlý test: 3 varianty x 2 seedy, 60 epoch, změna v epoše 30 -> ablation_more_goals/quick/
python ablation_more_goals/run_mg.py --quick --workers 6
python ablation_more_goals/analyze_mg.py --results ablation_more_goals/quick

# 3) plný běh: 3 varianty x 20 seedů, 200 epoch, změna v epoše 100 -> ablation_more_goals/results/
python ablation_more_goals/run_mg.py --workers 8                         # scénář goal
python ablation_more_goals/analyze_mg.py                                 # -> results/analysis/

python ablation_more_goals/run_mg.py --scenarios wm --workers 8          # scénář WM change
python ablation_more_goals/analyze_mg.py --scenario wm                   # -> results/analysis_wm/

python ablation_more_goals/run_mg.py --scenarios combined --workers 8    # oba najednou
python ablation_more_goals/analyze_mg.py --scenario combined             # -> results/analysis_combined/
```

## Prostředí

| Cíl | Poloha [m] | Barva |
|---|---|---|
| A | (1.45, 0.95, 0.55), volný prostor vpravo vpředu | modrá |
| B | (1.13, 0.92, 0.58), vlevo od stěn | zelená |
| C | (1.30, 1.05, 0.62), dále vpředu | oranžová |

- **Scénář `goal` (výchozí):** v epoše změny se cíl **A přesune za stěnu** na (1.425, 0.475, 0.575), do stejné oblasti jako v původní studii. Interest by měl přesměrovat trénink na cíl, který se zhoršil (jako Fig. 8 v článku).
- **Scénář `wm`:** v epoše změny se akce otočí o 170–180° kolem náhodné osy, stejně jako v `ablation/engine.py` (stejná rotace pro stejný seed). Cíle zůstávají na místě.
- **Scénář `combined`:** přesun cíle A za stěnu + rotace akcí současně.
- **Scénář `none`:** bez změny.
- Cíle jsou virtuální: dosažení se počítá ze vzdálenosti < 0.05. V okně je kreslí `draw_targets()` a červená koule FetchReach ukazuje aktuálně vybraný cíl.

## Co se oproti `ablation/engine.py` mění

1. **Vnímání** má 5 rozměrů: `[d_A, d_B, d_C, d_sklenice, dosaženo]`.
2. **Identita cíle** se určuje stejně jako v původním kódu, tedy podle toho, který rozměr je < 0.05.
3. V režimech exploration-path a improvement je epocha úspěšná **jen když robot dosáhne vybraného cíle**.
4. **Přepínání mezi explorací (objevováním cílů) a učením** dělají váhy z původního `engine_goal_change.py`: `x_exploration` = 60, `x_improvement` = 40, `choose_motivation` = softmax s měřítkem 10. Po každé epoše explorace, ve které se neobjeví nový cíl, se přesune 10 z `x_exploration` do `x_improvement`. V `engine_goal_change.py` tuto volbu přebíjel řádek „když existuje cíl, vždy improvement“, takže by se další cíle nikdy neobjevily. Tady to přebití zůstává jen pro případ, kdy není znám žádný cíl. Aktuální `x_exploration` se loguje v `epochs.csv`.

## Varianty

| Varianta | Výběr cíle | Kdy se trénuje utility model |
|---|---|---|
| `full` | interest (novelty + kompetence + diverzifikace), ε-greedy | podle změny kompetence ΔC |
| `no_interest` | náhodně | podle ΔC |
| `no_competence` | náhodně | po 10 úspěšných drahách |

## Metriky (`analyze_mg.py`)

- `all_goals_epoch`: epocha, kdy jsou známé všechny tři cíle
- `sel_entropy`: vyváženost výběru cílů (log2 3 = 1.58 je dokonale vyvážené)
- `sel_A_after`: podíl výběrů cíle A ve 20 epochách po změně (přesměrovává se pozornost na zhoršený cíl?)
- `succ_A_after`, `rec_A`: úspěšnost na A po změně a počet epoch do 3 úspěchů na A za sebou
- `succ_all_after`, `steps_after`: celkový výkon po změně

Grafy: `fig_selection` (podíl výběrů jednotlivých cílů v čase), `fig_success_goals` (úspěšnost na jednotlivých cílech) a `fig_steps`.
