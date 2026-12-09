# SAC + RND baseline

Model-free RL baseline (Soft Actor-Critic s RND curiosity) postavený tak, aby měl **stejný protokol a stejné informace** jako motivační engine. Odpovídá na požadavek recenzentů na srovnání s recentním RL a s intrinsickou motivací v deep RL.

## Spuštění (z kořenové složky repozitáře)

```bash
pip install stable-baselines3        # jediná nová závislost

python sac/run_sac.py --quick        # rychlý test: 2 seedy, 30 epoch -> sac/sac_quick/
python sac/run_sac.py --workers 8    # 2 varianty x 3 scénáře x 20 seedů -> sac/sac_results/
```

Výsledky se ukládají do `sac/sac_results/<scénář>/<varianta>/seed_xxx/` (rychlý test do `sac/sac_quick/`). Složka ablation se nemění. Runner je resumable stejně jako `run_ablation.py`.

## Co je stejné jako u enginu

| | Motivační engine | SAC + RND |
|---|---|---|
| Prostředí | FetchReach-v4 s fyzickými stěnami (tvůj XML) | stejné, vytvořené funkcí `ablation.engine.make_env` |
| Epizoda | 1 epocha, max. 200 kroků | stejné (199 akcí, při neúspěchu se zaloguje 200) |
| Cíle | náhodná poloha v každé epoše | **stejná sekvence cílů** pro stejný seed |
| Změna v epoše 100 | přesun cíle za stěnu, rotace akcí nebo obojí | stejné, **stejná rotace** pro stejný seed |
| Vnímání | [d_cíl, d_sklenice, dosaženo] | stejné (+ poloha chapadla, viz níže) |
| Souřadnice cíle | ne | ne |
| Odměna | žádná, jen efektance (událost „dosaženo“) | řídká: −1 za každý krok, 0 při dosažení cíle (epizoda končí) |
| Intrinsická motivace | RND, novelty, frustrace… | RND (stejná třída `RNDModule`) se stejným vstupem |
| Rozpočet interakcí | 200 epoch, učí se online | stejný |
| Bezpečnostní filtr | kandidáti protínající stěnu nebo mimo prostor se nevyberou | stejný test, akce se neprovede a dostane odměnu −1 |
| Metriky | kroky, úspěšnost, průniky do stěn… | stejný formát `epochs.csv` (+ sloupec `blocked`) |

## Varianty

- `sac_rnd`: učí se online po celých 200 epoch. Je to adaptivní RL baseline.
- `sac_rnd_frozen`: učí se jen do epochy 100, pak je politika zmrazená a deterministická. Odpovídá „předtrénovanému kontroléru“ po vzoru Moon et al. (2026), který se po změně už nedoučuje.

## Rozdíly, které je potřeba uvést v článku

1. **Poloha chapadla ve vstupu (`obs=pos+perception`).** Engine zná svou polohu, protože ji world model potřebuje k predikci dalších stavů. Ze samotných vzdáleností navíc nejde určit směr pohybu, takže SAC dostává polohu chapadla (normalizovanou na pracovní prostor) a posledních 3 snímků vnímání, ze kterých si směr k cíli odvodí. Striktní varianta jen se vzdálenostmi: `--set obs=perception`.
2. **Prospekce.** Engine vyhodnocuje vnímání *hypotetických* budoucích poloh (1000 kandidátů přes world model). Model-free SAC tuto schopnost ze své podstaty nemá. Je to rozdíl architektur, ne informací, a je to legitimní součást srovnání.
3. **Bezpečnostní filtr je stejný jako v enginu.** Akce, u které úsečka z koncového efektoru do predikovaného bodu (poloha + akce · dt) protne stěnu nebo bod leží mimo pracovní prostor, se **neprovede**. Krok se spotřebuje, robot zůstane stát a akce dostane nejhorší odměnu (`r_block` = −1, bez RND bonusu), takže se ji SAC naučí nenavrhovat. Predikce používá **skutečné mapování akcí** (`safety_filter=oracle`, výchozí): po změně WM se rotace v testu zohlední, takže akce do stěny se pozná správně i po změně. Agent o rotaci neví, jen za akci do stěny dostane −1. Je to přísnější než engine, který po změně používal do přepnutí WM nepřesnou lineární predikci. Varianta `linear` počítá s neotočenou akcí jako engine před přepnutím, `none` filtr vypne. Pokud je robot už mimo pracovní prostor, kontroluje se jen stěna, aby se mohl vrátit (engine to řeší nefiltrovanou náhradní akcí). Počet zablokovaných akcí je v `epochs.csv` ve sloupci `blocked`.
4. **Hyperparametry** jsou výchozí podle stable-baselines3 (gamma = 0.98 jako v RL Zoo pro Fetch, `learning_starts` = 1000 kroků). RND bonus je normalizovaný klouzavou směrodatnou odchylkou, váha β = 0.01. (První verze s odměnou +1 za cíl a β = 0.1 se naučila cíli vyhýbat, protože dosažení cíle ukončilo přísun kladného RND bonusu.) Všechno jde změnit přes `--set`, například `--set beta_rnd=0.05 learning_starts=500`.


### Zablokované akce: `block_mode`

- `shield` (výchozí od této verze): když navržená akce vede do stěny nebo mimo pracovní prostor, provede se **nejbližší platná akce** z 1000 náhodných kandidátů (podobně jako engine vždy provede platného kandidáta) a agent dostane navíc penalizaci `r_shield` = −1. Robot se tak nemůže zaseknout u stěny.
- `stay` (původní chování, použité v `sac/sac_results` a starších rychlých testech): akce se neprovede a robot zůstane stát. Politika pak často navrhuje stále stejnou zablokovanou akci a robot u stěny uvízne (po rotaci až 160 ze 200 kroků za epochu).
- U SAC + HER se penalizace ukládá s přechodem (`copy_info_dict=True`), takže platí i pro přepsané cíle.

## Testování

Protokol a logování jsem ověřil na mock prostředí s náhodnou politikou:

```bash
ABL_MOCK=1 python sac/run_sac.py --quick --policy random
```

Samotnou část SAC (stable-baselines3) jsem kvůli blokovanému PyPI vyzkoušet nemohl. Nejdřív proto spusť `--quick`; případná chyba je v `sac/sac_quick/<scénář>/sac_rnd/seed_000/log.txt`.
