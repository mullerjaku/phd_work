# Ablation study (IJRR revize)

Kód pro ablation study podle Reviewera 2. Engine je sjednocený port `engine_goal_change.py` (změna cíle) a `engine_wm_change.py` (změna world modelu). V každé variantě je vypnutá jedna komponenta motivačního enginu. Původní skripty ani třídy v `classes/` se nemění.

## Spuštění

Závislosti jsou stejné jako u původních skriptů: `gymnasium`, `gymnasium-robotics`, `mujoco`, `torch`, `scikit-learn`, `joblib`, `scipy`, `matplotlib`. Spouštěj z kořenové složky repozitáře.

```bash
# 1) rychlý test (2 seedy, 30 epoch, změna v epoše 15) -> ablation_quick/
python ablation/run_ablation.py --quick
python ablation/analyze.py --results ablation_quick

# 2) celá studie: 8 variant x 3 scénáře x 20 seedů = 480 běhů -> ablation_results/
python ablation/run_ablation.py --workers 8
python ablation/analyze.py
```

- Runner je **resumable**. Po přerušení (Ctrl+C, uspání) stačí spustit stejný příkaz znovu: hotové běhy se přeskočí a chybné se zopakují.
- Podle délky jednoho běhu z `--quick` (vypíše se `min`) odhadneš celkový čas. Běh má 200 epoch místo 30 a zhruba 480 / workers běhů.
- Simulace běží headless (`render_mode=None`).
- Jeden běh ručně: `python ablation/engine.py --scenario wm --variant full --seed 0 --out /tmp/test`.
- Podmnožina běhů: `--scenarios wm --variants full no_wm_switch --seeds 0-9`.

## Návrh experimentu (stejný jako v článku)

200 epoch, změna v epoše 100, 20 běhů. Seed určuje i osu a úhel rotace, takže varianty se porovnávají se stejnou změnou (párový design).

| Scénář | Změna v epoše 100 |
|---|---|
| `goal` | cíl se přesune za stěnu: [1.40–1.45, 0.45–0.50, 0.55–0.60] |
| `wm` | akce se otočí o 170–180° kolem náhodné 3D osy |
| `combined` | obojí současně |

| Varianta | Co je odstraněno |
|---|---|
| `full` | nic (kompletní engine) |
| `no_curiosity` | explorace hodnotí kandidáty náhodně místo RND curiosity |
| `no_frustration` | váhy novelty/UM jsou pevné 0.3/0.7, frustrace je nemění |
| `no_interest` | cíl se vybírá náhodně místo podle interestu |
| `no_competence` | UM se trénuje po pevném počtu úspěchů (10) místo podle ΔC; cíl se vybírá náhodně |
| `no_um_selection` | typ UM se volí náhodně místo gradientního skóre (Eq. 17–19) |
| `no_um_ensemble` | exploration-path používá jen novelty, bez členu ensemblu (mean − std) |
| `no_wm_switch` | learned WM se nikdy neaktivuje, zůstává předdefinovaný lineární model |

**Pozor:** v simulaci existuje jen jeden cíl. Výběr cíle (`no_interest`) proto nemá co ovlivnit a výsledek bude téměř shodný s `full`. Je to legitimní výsledek, ale efekt interestu dokládá spíš reálný robot se 2 cíli (Fig. 8). Proto je přidaná i varianta `no_competence`, která odstraňuje kompetenci tam, kde v simulaci skutečně působí, tedy při plánování tréninku dovedností.

## Metriky (`analyze.py`)

| Metrika | Význam |
|---|---|
| `recovery_epochs` | počet epoch po změně, než se klouzavý medián (5 epoch) vrátí na ≤ max(1.5·pre, pre+5). Pokud k tomu nedojde, hodnota je cenzurovaná na 100. |
| `adapt_cost` | průměr kroků za epizodu po změně (plocha pod křivkou) |
| `degradation` | špička klouzavého mediánu po změně minus výkon před změnou |
| `final_steps`, `post_success` | výkon na konci běhu a podíl úspěšných epizod po změně |
| `discovery_epoch` | epocha prvního objevení cíle (účinnost explorace) |
| `collisions_post` | provedené pohyby, které vnikly do objemu stěny (AABB), tedy bezpečnost |
| `unfiltered_post` | kroky, kdy žádný kandidát neprošel filtrem a původní fallback provedl náhodnou **nefiltrovanou** akci |
| `latency_ms` | doba rozhodnutí na krok (generování a ohodnocení 1000 kandidátů) |

Statistika: každá varianta se porovnává s `full` testem Mann–Whitney U s Holmovou korekcí přes varianty. Velikost efektu udává Cliffovo δ.

Výstupy jsou v `ablation_results/analysis/`:

- `table_ablation.tex`, `report.md`, `summary.csv`, `stats.csv`, `per_run_metrics.csv`
- grafy `fig_curves_<scénář>`, `fig_summary`, `fig_wm_error` a `fig_collisions` ve formátech PDF a PNG, s většími fonty

## Analýza citlivosti (Reviewer 2)

Libovolný parametr z `engine.DEFAULTS` jde přepsat přes `--set`. Každé nastavení dej do vlastní složky:

```bash
for e in 0.1 0.3 0.5; do
  python ablation/run_ablation.py --variants full --set epsilon=$e --out ablation_sens/epsilon_$e
done
python ablation/analyze.py --results ablation_sens/epsilon_0.1
```

Kandidáti na analýzu citlivosti: `epsilon`, `PT`, `frust_window`, `fixed_w_nov`/`fixed_w_um`, `dc_high`, `wm_delta`, `reach_tol`, `n_candidates`.

## Odchylky od původního kódu

Rozhodovací logika je převzatá řádek po řádku. Liší se jen tyto body (v kódu označené `# DEVIATION`):

1. Kandidáti se hodnotí dávkově (jedno volání modelu pro všech 1000 kandidátů). Výsledné skóre je stejné, jen výpočet je mnohem rychlejší. Kontrola kolizí přes vektorizovaný slab test dává na 5000 náhodných segmentech stejné výsledky jako `hit_the_glass_3d`.
2. Každý běh má vlastní složku s daty (`Goals.txt`, `Data.json`, `models/`…), takže běhy mohou jet paralelně.
3. `full` obsahuje přepínání world modelu ve všech scénářích, jak architekturu popisuje článek. V `engine_goal_change.py` (scénář goal) WM nebyl.
4. Geometrický filtr po přepnutí na learned WM používá skutečnou rotaci (tak to dělá `engine_wm_change.py`), ale jen pokud je rotace opravdu aktivní.
5. Opravené pády: `data_and_usg` bez dat, ensemble bez trénovacích dat a `learned_goals_list` po zapomenutí cíle. Případné náhradní volby se počítají ve sloupci `fallbacks`.

## Nesoulad mezi kódem a článkem (k opravě v textu nebo kódu)

- **Interest:** článek uvádí w = (0.5, 0.25, 0.1) a Int = w1·Nov **−** w2·ΔC + w3·(1−Div) s výběrem přes softmax + ε (Eq. 12). Kód používá (0.5, 0.5, 0.1), **+**ΔC a argmax s ε-greedy.
- **Frustrace:** článek uvádí počáteční váhy 0.3/0.7, kód začíná na 0.0/1.0.
- **Přepínání WM:** článek popisuje Eq. 1 (okno N = 200, podíl chyb > 0.5). `engine_wm_change.py` přepne po **prvním neúspěšném** epizodě s `reached_last == 0` a už nikdy nepřepne zpět. Engine umí obojí: `--set wm_trigger=error_window`. Výchozí je chování kódu.
- **Bezpečnost:** filtr kolizí není nezávislý na modelu. Před přepnutím používá lineární predikci, která je po rotaci chybná, a po přepnutí ground-truth rotaci (oracle). Pokud neprojde žádný kandidát, provede se náhodná nefiltrovaná akce. Metriky `collisions_post` a `unfiltered_post` to kvantifikují, což se hodí pro odpověď na safety připomínku.
- Původní skripty běží 500 epoch se změnou v epoše 150, článek uvádí 200/100. Engine používá 200/100.

## Testy

`ablation/tests/` obsahuje kinematickou náhradu FetchReach a numpy náhrady torch modulů. Slouží **jen** ke kontrole, že kód projde všemi cestami, a jejich čísla nemají žádný význam:

```bash
ABL_MOCK=1 python ablation/run_ablation.py --quick --workers 2
```
