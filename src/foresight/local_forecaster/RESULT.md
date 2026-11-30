# Laya (fine-tuned System One model) as the opponent forecaster inside Pokémon expectimax

Status: DONE (2026-09-26). The Showdown server on port 8001 is stopped. Zero API spend.

## Real-engine search (2026-11-21/22, AWS; supersedes the approximate-simulator results below)

**Change.** Transitions now come from poke-engine (pmariglia, MIT; gen8 build) instead of `model.py`. Code: `pe_state.py`
(poke-env Battle -> engine State; hidden opponent moves/item/ability filled with the most common Showdown random-battle
set consistent with what is revealed, sampled from Showdown's own generator via `engine/gen_randsets.js`; unseen
opponents are full-HP placeholders; our moves Showdown reports unavailable are disabled), `pe_search.py` (level-wise
expectimax, one batched forecaster call per level; forced switches resolved by a matchup rule inside the turn),
hook in `bots.py` (`ENGINE=1`). Laya still reads the same `model.S` text it was trained on (`pe_state.sync`).
Knobs: `OPP_CAP=root,deep` (opponent replies kept), `OUR_K`, `MINIMAX=λ` (action value = (1-λ)·forecast-weighted
mean + λ·worst kept reply), `LEAF` (`fp` = port of poke-engine's evaluator; `val:<ckpt>` = learned value).
Opponent "AB" = SimpleHeuristics without Dynamax (dev); "ABYSSAL" = PokéChamp's Abyssal, gen8, no Dynamax, 20-battle
chunks (held-out, the paper's protocol). 95% CIs (normal approx.). Machines: g5.2xlarge (A10G) for Laya, c7i.8xlarge for
free models. Laya costs ~9 ms per forecast on the A10G.

**Engine vs approximate simulator (dev, AB, heuristic forecaster, same session).** Depth 2: 70% (42/60) vs 52% (31/60).
Depth 1: 58% (35/60) vs the old 30%.

**Held-out: vs Abyssal, depth 2, full width (all opponent replies, all our actions), FP leaf, n=200 unless noted.**

| forecaster | λ=0 (pure expectimax) | λ=0.25 | λ=0.5 |
|---|---|---|---|
| uniform | 80.0 ± 5.5 | 76.5 ± 5.9 | 78.0 ± 5.7 |
| heuristic (damage softmax) | 77.5 ± 5.8 | 82.5 ± 5.3 | 75.5 ± 6.0 |
| Laya (fine-tuned) | 78.1 ± 6.4 (n=160) | **83.0 ± 5.2** | 78.7 ± 6.3 (n=164) |
| *reference: poke-engine's own iterative-deepening expectiminimax, 1 s/turn* | 83.5 ± 5.1 | | |

Published (same protocol): PokéChamp GPT-4o 70%, PokéChamp Llama-3.1-8B 64%, PokéLLMon 56%; our old simulator 56.5%.
At full width the forecaster choice is within noise.

**Matched budget: the search may keep only the forecaster's top-k opponent replies (λ=0, Abyssal).**

| | uniform | heuristic (49% top-1) | Laya (75% top-1) |
|---|---|---|---|
| depth 2, top-1 | 54.0 ± 4.9 (n=400) | 61.3 ± 4.8 (n=400) | **69.8 ± 3.7 (n=600)** |
| depth 2, top-2 | 69.0 ± 6.4 | 76.5 ± 5.9 | 76.0 ± 5.9 |
| depth 3, top-1 (OUR_K=5) | 41.0 ± 6.8 | 59.0 ± 6.8 | 62.0 ± 6.7 |
| depth 3, top-2 (OUR_K=5) | 59.5 ± 6.8 | 71.5 ± 6.3 | — |

Under a tight budget, win rate rises with forecast accuracy: Laya − heuristic = +8.5 points at depth-2 top-1 (z ≈ 2.8,
p ≈ 0.006); Laya − uniform = +15.8. (Laya top-1 ran as three 200-game batches: 68.5, 69.0, 72.0.) With two kept replies the heuristic catches up.

**Budget curve (Abyssal, depth 2, OUR_K=9, n=200 unless noted).** "kept" = mean opponent replies kept per node
(logged per decision since 2026-11-22). Mass rules keep replies until the forecaster's probability mass reaches m.

| pruning rule | uniform: win (kept) | heuristic: win (kept) | Laya: win (kept) |
|---|---|---|---|
| top-1 | 54.0 (1.0, n=400) | 61.3 (1.0, n=400) | **69.8** (1.0, n=600) |
| mass 0.5 | 66.5 (1.74) | 74.5 (1.73) | 72.5 (1.37) |
| top-2 + λ=0.25 | 75.5 (1.86) | 75.5 (1.85) | 79.0 (1.82) |
| top-2 | 69.0 | 76.5 | 76.0 |
| mass 0.7 | 80.0 (2.76) | 83.0 (2.52) | 74.0 (1.81) |
| top-3 | 81.0 (2.68) | 80.5 (2.65) | 83.0 (2.64) |
| mass 0.85 | 79.0 (3.55) | 82.3 (3.19, n=400; batches 87.0, 77.5) | 82.5 (2.45) |
| mass 0.85 + λ=0.25 | 77.5 | 78.0 | 77.5 |
| mass 0.95 | 81.0 | 77.5 | 79.4 (n=155) |
| all + λ=0.25 | 76.5 | 82.4 (n=500) | 83.0 |
| *poke-engine native id, 1 s* | | 83.8 (n=500) | |

Laya's calibrated, sharper forecasts reach a given mass with fewer replies (mass 0.5: 1.37 vs 1.73), but beyond the
top-1 budget the win rates are within noise of the heuristic's. From about 2.5 kept replies on, every forecaster sits
at 77-84%, level with the native engine. Wall-clock caveat: Laya costs ~9 ms per forecast on an A10G, the heuristic ~0.

**Depth 3 with mass pruning (OPP_CAP=9,3, OUR_K=4, mass 0.85).** Uniform 74.5, heuristic 78.5: still below depth 2.
Laya depth 3 was stopped (24 s per turn, 15/23).

**Determinization (WORLDS=K: world 0 = most likely sets, others sampled by generator frequency; root values averaged).**
Heuristic, full width, λ=0.25: 1 world 82.4 (n=500); 4 worlds 87.0 then 80.6 on replication (pooled ~83.5); 8 worlds
76.1 (n=88, partial). Mass 0.85: heuristic 81.5, uniform 79.0 with 4 worlds (same as 1 world). No reliable gain.
Two single-batch 87% results did not replicate, so 200-game batches carry about ±5 points of real noise.

Laya with 4 worlds (full width, λ=0.25): 119/135 then 57/69 on replication, pooled 176/204 = **86.3 ± 4.7**, vs the
heuristic with 4 worlds pooled 497/600 = 82.8 ± 3.0 and Laya with 1 world 83.0 ± 5.2. Suggestive (+3.5), not significant.

**Forecaster as an MCTS prior (`pe_mcts.py`, `MCTS=1`).** Decoupled MCTS over poke-engine, one node per turn: our action
by UCB1, the opponent's by PUCT with the forecaster's distribution as prior (AlphaZero-style); chance sampled from
engine probabilities; FP leaf at a 4-turn horizon. Batched: 16 simulations per round with a virtual loss, one
forecaster call per round, forecasts cached by input text, a node is expanded on its 2nd visit (≈75 Laya forecasts
and ≈2.5 s per move at 1,000 iterations on an A10G). Abyssal, n=200:

| iterations | uniform prior | heuristic prior | Laya prior |
|---|---|---|---|
| 1,000 | 71.0 ± 6.3 | 75.5 ± 6.0 | 73.9 (34/46, running) |
| 3,000 | 77.0 ± 5.8 | 81.0 ± 5.4 | (11/15, running) |
| unbatched, expand on 1st visit: 200 / 1,000 | 70.5 / 75.5 | 77.0 / 82.0 | — |
| *poke-engine native MCTS (Rust), 1 s / 3 s* | | 86.5 ± 4.7 / 88.0 ± 4.5 | |

Horizon (heuristic, 1,000 iterations, unbatched): 2 turns 75.5, 4 turns 82.0, 8 turns 76.0. Opponent sampled from
the forecast instead of PUCT: 78.5. A better prior is worth ≈ +4 points at equal iterations; our Python MCTS stays
below the native Rust MCTS, which runs ~100x more simulations.

**Second held-out opponent: PokéChamp's `OneStepPlayer`** (`PC_BOT=onestep`; caveat: it warns that its gen8 move-set
data is missing, so it plays below its design strength). n=200: full width λ=0.25: uniform 87.5, heuristic 87.5,
Laya 91.0; top-1: uniform 73.0, heuristic 81.0, Laya 75.5; poke-engine native id 1 s 86.5.

**Forecast accuracy on Abyssal's real moves** (`score_turns.py` on turns saved during search games; ~1,500 scorable
turns each; candidate space = revealed moves + an "unrevealed move" placeholder per type + switches):

| | Laya | heuristic | uniform |
|---|---|---|---|
| gen8: top-1 / NLL / ECE | **81.4% / 0.466 / 0.033** | 45.2% / 1.067 / 0.100 | 36.8% / 1.046 / 0 |
| gen9: top-1 / NLL / ECE | **78.5% / 0.547 / 0.046** | 46.8% / 1.085 / 0.104 | 36.7% / 1.046 / 0 |

**Splitting the "unrevealed move" mass (`SPLIT=1`).** The forecasters predict over revealed moves plus a placeholder
for unrevealed ones; the search used to spread the placeholder's probability evenly over the engine's guessed
unrevealed moves, so a top-1 search often expanded an arbitrary guess. `SPLIT=1` shares it by a softmax over the
engine's damage estimate against our active. Top-1 budget (OPP_CAP=1,1), Abyssal, n=200 unless noted:

| | uniform | heuristic | Laya |
|---|---|---|---|
| gen8, even split | 54.0 (n=400) | 61.3 (n=400) | 69.8 (n=600) |
| gen8, damage split | 60.0 (n=600) | 67.7 (n=600) | **75.3 (n=538)** |
| gen9, even split | 56.5 | 58.5 | 60.5 |
| gen9, damage split | 57.5 (n=400) | 63.3 (n=400) | **68.8 (n=400)** |
| gen8, top-2 + damage split | 71.2 (n=400) | 71.8 (n=400) | **80.5 (n=200)** |
| gen9, top-2 + damage split | 66.5 | 73.0 | — |

The split adds ≈ +6 points for every forecaster at top-1; the ordering uniform < heuristic < Laya holds in both formats.
Laya − heuristic: gen8 top-1 +7.6 (z ≈ 2.9, p ≈ 0.004); gen8 top-2 +8.7 (z ≈ 2.4); gen9 top-1 +5.5 (z ≈ 1.6, p ≈ 0.10).
(An early 79-81% for Laya at ~150 games regressed.)
Deeper with top-1 + split (OUR_K=4 at d3, 3 at d4): uniform 60.0 / 53.0 / 41.5 at d2 / d3 / d4; heuristic 67.7 / 64.5 /
56.5; Laya 75.3 / 61.5 (rerun after the bug fix; first run 60.0). Depth on a single predicted line loses even with the best forecaster.
At full width the split *hurts*: λ=0.25 heuristic 73.0 (n=200) vs 82.4 (n=500) without it; uniform 73.0 vs 76.5.
So `SPLIT=1` is for aggressive pruning only.

**gen9 replication (gen9randombattle vs gen9 Abyssal; `.venv9` = poke-engine built with terastallization; our bot
never terastallizes; opponent Tera is modelled when revealed).** n=200: full width λ=0.25: uniform 78.0, heuristic 81.5,
Laya 83.3 (90/108, running); top-2: uniform 64.5, heuristic 74.5; poke-engine native id 1 s 77.0, MCTS 1 s 81.5.

**Depth (Abyssal, heuristic forecaster, λ=0.25).** d1 68.0 ± 6.5; d2 (full width) 82.5 ± 5.3; d3 (OPP_CAP=9,3,
OUR_K=3) 79.0 ± 5.6; d4 (OPP_CAP=9,2, OUR_K=2) 74.5 ± 6.0. Deeper searches must narrow, and so far the narrowing costs
more than the extra ply gains. Uniform d3 (same widths) 81.0 ± 5.4.

**Why depth 3 loses: three fixes tested (2026-11-24, Abyssal gen8, depth 3, n=200 each).** A `_map_opp` divide-by-zero
(forecaster mass on moves when the engine offers the opponent no move, e.g. a forced switch) made 1.5% of d3 turns and
0.4% of d2 turns fall back to a default order; fixed, and the d3 baselines rerun. `fw` = keep every reply below the root
(`OPP_CAP=1,9` or `9,9`); `rs` = `RESAMPLE=8`: every node below the root gets the opponent's unrevealed moves, ability and
item from one of 8 sets sampled from the generator (anything already changed in that branch, like a consumed item, is
kept); `val` = learned leaf.

| d3 search | baseline | + all replies deeper (fw) | + fresh world per node (rs) | + learned leaf (val) | d2 reference |
|---|---|---|---|---|---|
| Laya, top-1 + split | 61.5 | **75.5** | 64.5 | 61.0 | 75.3 |
| heuristic, top-1 + split | 64.5 (old) | 69.0 | 65.5 | 57.5 | 67.7 |
| heuristic, λ=0.25, OPP_CAP=9,3 | 80.0 | 72.5 (9,9) | 79.0 | too slow (61 s/turn) | 82.5 |

- Pruning to the predicted reply *below the root* is what made depth 3 collapse: keeping all replies there gives Laya
  back +14 points, but only back to its depth-2 level (75.5 vs 75.3), not above it.
- For the hedged full-width search, widening the deep levels hurts (72.5 vs 80.0), likely because the λ worst-case term
  then ranges over every deep reply and becomes too pessimistic.
- Resampling hidden sets and the learned leaf do not help at depth 3.
- Depth 3 still never beats depth 2 here.

**More and better fine-tuning data (2026-11-25/27).** New data, never touching Abyssal: 18,373 human gen8 Random
Battle replays from the PokéChamp dataset (`replay_ds.py`, both points of view, 612k usable opponent decisions) and
~18k new gen8 bot-vs-bot battles (engine search d1/d2, poke-engine MCTS, simple bots; 759k decisions). New recipe:
full fine-tune (`K=-1`), candidate order shuffled in training (`SHUF=1`; the first listed candidate is the label 67% of
the time in the old bot data, 57% in the new, 46% in human data), 150k rows, 1 epoch (control: 30k old rows, 5 epochs).
A bug made the first two runs fit temperature on shuffled logits against unshuffled labels (T stuck at the 3.0 grid
edge); fixed in `train_laya.py` (eval keeps natural order) and refit with `refit_temp.py`. Abyssal = the 1,560 scored
Abyssal decisions in `turns_g8eval.pkl`; win rate = depth 2, OUR_K=9, split, vs Abyssal, n=200 (± ~3 pts).

| opponent model | T | human test acc / NLL | Abyssal acc / NLL / ECE | win, top-1 + split | win, top-2 + split |
|---|---|---|---|---|---|
| old (10k old bot rows, top 4 layers) | 1.35 | 56.3 / 1.044 (T refit 2.3) | 81.4 / 0.466 / 0.033 | 73.5 (3 runs) | 78.5 (2 runs) |
| control: old bot data, new recipe | 3.5 | 56.5 / 1.116 (T 5.0) | 84.6 / 0.451 / 0.028 | 64.5 | 73.0 |
| human gen8 data | 1.2 | **66.7 / 0.800** | 81.1 / 0.463 / 0.053 | 73.0 | 76.5 |
| new bot data | 1.15 | — | **86.7 / 0.348 / 0.028** | 72.0 | 75.5 |

Gen9 human model (400k-row sample of 6.6M decisions from 144k gen9 replays, same recipe, T 1.15): human test 65.7 /
0.844; Abyssal gen9 (`turns_g9eval.pkl`, 1,519 decisions) 79.3 / 0.503 / 0.046 vs the old gen9 model's 78.5 / 0.547 / 0.046.

- More data helps forecasting a lot: the new bot data cuts Abyssal NLL by a quarter (0.466 → 0.348), and human data
  lifts accuracy on held-out human play by 10 points with near-perfect calibration.
- Better forecasts did not turn into more wins at depth 2: every new model is within noise of the old one or below it.
  The overconfident control (T 3.5) is clearly worse at top-1 (64.5 vs 73.5) despite higher accuracy, so calibration,
  not accuracy, is what the pruned search depends on.

**Win rates pooled over all runs (2026-11-30; 400 more games per top-2 arm, n = 600-800, ± ~1.7 pts).**

| opponent model | top-1 + split, d2 | top-2 + split, d2 | d3, all replies below root (n=200) |
|---|---|---|---|
| old | 73.5 (441/600) | 77.3 (618/800) | 75.5 (151/200) |
| human gen8 data | 71.7 (430/600) | **78.7** (472/600) | 69.5 (139/200) |
| new bot data | 72.0 (144/200) | 77.5 (465/600) | 73.0 (146/200) |

- With enough games the three forecasters are tied at depth 2 (top-2: 77.3 / 78.7 / 77.5). Top-2 beats top-1 by ~5
  points for every forecaster, so keeping a second reply matters more than which forecaster supplies it.
- Depth 3 with all replies kept still does not beat depth 2 for any forecaster.

**Hedging (dev, AB, heuristic, full width, depth 2, n=300).** λ = 0 / 0.25 / 0.5 / 0.75 / 1: 63.0 / 69.0 / 68.3 /
60.7 / 62.0. Uniform at λ=0.5: 68.7. poke-engine native: id 72.0, MCTS 69.3. Pruned (OPP_CAP=3,2, OUR_K=2) λ=0: 59.3.

**Learned leaf (`value_feats.py`, `train_value.py`, `value_model.py`).** 83 engine-state features (material, status,
boosts, hazards/screens, engine damage-calculator matchups, speed order, KO-race, bench answers), gradient-boosted
trees, side-swap augmentation and symmetrised prediction. Data: 703,564 states from depth-1/2 engine games vs
SimpleHeuristics, MaxBasePower, Random and self-play (`VLOG=1`); split by battle tag, 15% held out.
Held-out (105,034 states): log-loss 0.524 vs 0.583 for the FP leaf (constant 0.674); ECE 0.028 vs 0.110; accuracy
72.9% vs 70.6%; the gain is in the last third of games (0.378 vs 0.498). In play it does not help beyond depth 1:
dev AB d1 59.3 vs 53.0 (FP); d2 58.3 vs 59.3; Abyssal d2 λ=0.25 78.4 ± 8.0 (n=102) vs 82.5 ± 5.3. It is also ~10x
slower per leaf. Temperature scaling fitted on training data made calibration worse, so the raw model is used.

**Takeaways.** (1) The approximate simulator was the bottleneck; with a real engine a depth-2 search beats every
published LLM agent on this protocol, with no LLM. (2) A calibrated forecaster matters when it decides *which* replies
get searched (tight budgets), not when every reply is searched anyway. (3) Mixing a little worst-case into the
forecast-weighted value (λ≈0.25) helps; pure expectimax trusts the forecast too much.

## Question
Can a fast, calibrated, non-generative System One model, fine-tuned on Pokémon outcomes, act as the forecaster inside an engine-style lookahead search? Here it predicts the opponent's next action and supplies the opponent-node probabilities of a depth-2 expectimax. How does the resulting agent compare with published LLM agents under PokéChamp's Abyssal protocol?

## Setup
- **Search.** Copied from `pilots/pokemon_search`: an approximate simulator and a depth-2 expectimax. Opponent nodes keep 90% probability mass (at most 3 replies at the root, 2 deeper), chance nodes are pruned, and the leaf is the HP balance. Laya supplies the opponent-node probabilities.
- **Opponent and protocol.** PokéChamp's real AbyssalPlayer in gen8randombattle with dynamax off, on our own local Showdown server. The Abyssal process is restarted every 20 battles because it leaks memory. We also played SimpleHeuristicsPlayer in gen9randombattle.
- **Training data (free).** Bot-vs-bot battles on the local server: 3,150 gen9 and 1,000 gen8 (SimpleHeuristics, MaxBasePower, Random, and an HP-leaf search bot). Every decision of both sides is logged. The label is the opponent's actual next action, mapped onto the candidate list the search uses (revealed moves plus placeholder "unrevealed STAB" moves, and switches to seen bench units). About 5% of turns (switches to unseen units) have no candidate and are dropped. Splits are by battle.
- **Opponent history.** Parsed live from the battle log, with the same code at train and play time. It covers the opponent's last 5 actions (move or switch, whether it was threatened with a KO, whether the move was its highest-damage option, status moves, repeats) and our last 3 action kinds, rendered as text.
- **Laya.** convaiinnovations/laya (421M, ModernBERT-large). **Partial fine-tune**, not the full model:
  - Top 4 of 28 encoder layers plus the typed decision head, 75M trainable parameters.
  - Laya's RLCD proper-scoring loss (log + spherical score), AdamW, bf16 autocast on MPS.
  - 10,000 training rows, one epoch (33-35 min). Temperature fitted on validation.
  - Input: precomputed position facts from `fmt.py`, compact rosters and the history text, asked as a typed `choice` question over the labelled candidates.
  - Two models: one trained on gen9 data and one on gen8 data.
  - Peak memory was about 9-10 GB in training and about 4 GB per battle process at inference.
- **Not run.** Full fine-tune, frozen-encoder head, laya-multilingual, raw-log inputs, Qwen/MLX LLM baselines and Kev. Kev (jaredpalmer/kev-*) is open-weight, Qwen-based LoRA adapters. These were dropped when the user restricted the scope to Laya plus published numbers.

## 1. Laya opponent-action forecasts (offline, held-out battles)

| Laya model | eval set | n | top-1 acc | NLL | ECE (top-1) |
|---|---|---|---|---|---|
| zero-shot (shipped temperature) | gen9 bot test | 2,000 | .434 | 1.148 | .026 |
| fine-tuned + history, gen9 | gen9 bot test | 4,000 | .718 | .702 | .015 |
| fine-tuned + history, gen8 | gen8 bot test | 3,754 | .796 | .542 | .018 |
| fine-tuned + history, gen9 | **Abyssal's actual moves** (100 logged battles) | 1,963 | .730 | .622 | .041 |
| fine-tuned + history, gen8 | **Abyssal's actual moves** (100 logged battles) | 1,963 | .754 | .582 | .027 |
| fine-tuned + history, gen9 | Abyssal's actual moves (68 other battles) | 1,282 | .753 | .581 | .024 |
| fine-tuned + history, gen8 | Abyssal's actual moves (68 other battles) | 1,282 | .775 | .540 | .034 |

- There are about 3.3 candidate actions per turn (uniform accuracy .33).
- Fine-tuning moves Laya from near chance to 72-80% top-1 with good calibration. It transfers to the real Abyssal bot at 73-78%.
- By opponent type (gen9 model): MaxBasePower .93, SimpleHeuristics .82, HP-leaf search bot .58, Random .41.
- Caveat: candidates are listed with revealed moves in order of first use. Part of the accuracy on repetitive bots may come from that ordering.
- Zero-shot Laya as a P(win) forecaster is worse than the base rate (Brier .377 vs .250, AUROC .59). This matches what zero-shot Jev showed earlier: without domain training, System One forecasts are not usable here.

## 2. Win rates: Laya-driven depth-2 expectimax vs published agents (95% Wilson CIs)

| agent | vs Abyssal, gen8 (PokéChamp protocol) | vs SimpleHeuristics, gen9 |
|---|---|---|
| **Laya (gen8-trained) opp model + HP leaf, depth 2** | **60.0% [50.2-69.1]** (n=100, subset) | — |
| **Laya (gen9-trained) opp model + HP leaf, depth 2** | **56.5% [49.6-63.2]** (n=200) | **60.5% [53.6-67.0]** (n=200) |
| Laya (gen9-trained) opp model + Foul Play leaf, depth 2 | 38.2% [27.6-50.1] (n=68, stopped early) | — |
| *published:* PokéChamp (GPT-4o) | 70% | — |
| *published:* PokéChamp (Llama-3.1-8B) | 64% | — |
| *published:* PokéLLMon | 56% | — |

- **gen9-trained Laya vs Abyssal:** the first 100 battles went 64-36 and the second 100 went 49-51.
- **gen8-trained Laya vs Abyssal (100 battles):** it is 2.4 points more accurate on Abyssal's moves than the gen9 model and won 3.5 points more. The direction is consistent, but the difference is within noise.
- **Foul Play leaf.** This is a Python port of poke-engine `src/genx/evaluate.rs` (MIT, attribution in `evals.py`); Foul Play's own GPL code is not used.
  - Kept: alive +30, 100·HP fraction, status penalties (burn uses the physical-move rule), active boost terms, and the per-Pokémon floor.
  - Dropped, because model.py doesn't track them: items, abilities, hazards, volatiles (substitute, confusion, leech seed), side conditions, tera.
  - It was mapped linearly so that one healthy Pokémon = 1/3 unit on the search's [0,4] scale.
  - It did clearly worse than the HP leaf. Likely reason: without hazards and volatiles, and with the boost weights on top of our approximate simulator, the leaf rewards simulated stat-boosting and status lines. The user stopped the arm at 68 battles.
- **Reference.** Our search with its hand-built damage-softmax opponent model (no Laya) scored 56.7% vs Abyssal (n=300) and 62.2% vs SH (n=400), with the same search and HP leaf. That is listed only as an internal reference.

## 3. Latency and search size (Apple M5, MPS)

| measurement | value |
|---|---|
| Laya opponent forecast, single process, batch 1 / 4 / 16 / 64 | 84 / 45 / 39 / 36 ms per forecast |
| forecasts that fit in a 15 s turn (batch 1 → 64) | ~180 → ~410 |
| equivalent tree nodes per 15 s (≈4.8 nodes per opponent forecast in this search) | ~850 → ~1,950 |
| used by the depth-2 search per turn | ~15 forecasts, ~73 nodes |
| turn time in play, 4 concurrent battles sharing the GPU (gen9 model vs Abyssal / vs SH / gen8 model vs Abyssal) | mean 2.7 / 3.1 / 4.1 s; p95 4.5 / 5.7 / 7.1 s; max 6.1 / 9.9 / 11.0 s |
| turns over the 15 s limit | 0 |
| errors | 0 in the Abyssal runs; 3 of about 5,500 decisions vs SH (a poke-env move-data KeyError, which falls back to a random move) |

A first Laya launch had a logging bug (float32 in JSON) that turned every move random. It was discarded and rerun, and none of those battles are counted.

## Verdict: MIXED
- **Forecasting: PROMISING.** Fine-tuned on 10k free bot-vs-bot positions, Laya predicts the real Abyssal bot's next action 73-78% of the time with low calibration error (ECE .02-.04). It runs at 36-84 ms per forecast, so hundreds of forecasts fit in a turn.
- **Playing strength: comparable, not better.** The Laya-driven depth-2 search reaches 56.5% (gen9 model, n=200) and 60.0% (gen8 model, n=100) vs Abyssal. That is on par with PokéLLMon (56%), within the CI of PokéChamp with Llama-3.1-8B (64%), and below PokéChamp with GPT-4o (70%).
- Better opponent forecasts did not measurably raise win rates at these sample sizes. Laya's win rates tie the same search driven by a hand-built heuristic opponent model.

## What the abstract could honestly claim
1. A 421M System One model fine-tuned on free self-generated bot battles becomes an accurate, calibrated opponent forecaster: 72-80% top-1 on held-out bots and 73-78% on PokéChamp's Abyssal bot, vs 43% zero-shot. It takes tens of milliseconds per forecast, with no API cost.
2. Used as the opponent model in a depth-2 expectimax, it yields an LLM-free agent at 56-60% vs Abyssal under PokéChamp's protocol. That is comparable to PokéLLMon (56%) and PokéChamp-Llama-8B (64%, within CI), using a laptop and roughly 3 s per turn. Frame it as "comparable at far lower cost", **not** "better". It is below PokéChamp-GPT-4o (70%).
3. Zero-shot System One forecasts are miscalibrated for this domain (P(win) Brier .38 vs .25 base rate). Domain fine-tuning is what makes them usable.
4. Do not claim that better forecasts translate into more wins: that link is not established here (n=100-200, CIs ±7-10 points). Do not claim the Foul Play evaluator helps: in our approximate simulator it hurt.

## Appendix: earlier non-Laya runs (context only; not part of the Laya comparison)
Before the user narrowed the scope, feature-based models were run as sanity baselines. Details are in `data/arm_results.jsonl`, `data/base_gen*.json` and `data/summary_gen9randombattle.json` (`report.py`, `collect.py`).
- **Trained P(win) leaves.** Logistic/GBM on 28 hand features are calibrated (ECE ≈ .02-.03) but rank positions barely better than the raw HP balance (AUROC .85 vs .85).
- **Leaf vs depth, and overconfident vs calibrated leaf.** Leaf and depth ablations vs SH (n=200 each) gave non-monotone depth curves. The deliberately overconfident leaf (logit×3) was 10 points worse than the calibrated one at depth 1, equal at depth 2 and 6 points worse at depth 3. None of these differences are significant.
- **Excluded latencies.** The depth-3 arms were paused by SIGSTOP for thermal reasons, so their latency figures are invalid.

## Files
- **Code:**
  - `gen_data.py` (logged bot battles), `build_ds.py` (datasets and history), `hist_live.py` (live history), `slim.py`.
  - `train_laya.py` (partial fine-tune, RLCD loss), `laya_util.py`.
  - `evals.py` (search evaluators; ported poke-engine evaluator `FPLeaf`), `bots.py`, `run_arm.py` (arms; chunked Abyssal with a memory watchdog).
  - `score_turns.py` (scoring on Abyssal's real moves), `scripts/bench_laya.py` (latency), `collect.py`, `report.py`.
- **Results:**
  - `data/arm_results.jsonl`, `data/battles_log.jsonl` (per-battle outcomes), `data/dec_*.jsonl` (per-decision latency and tree size).
  - `data/score_turns_*.json`, `data/summary_gen*.json`, `logs/bench_laya.log`.
- **Checkpoints:** `ckpt/laya_opp_hist_gen9randombattle.pt`, `ckpt/laya_opp_hist_gen8randombattle.pt` (trainable-parameter overlays).

<!-- NIGHT:START -->
## Overnight batch (2026-09-26/27; one job at a time; auto-updated by `night_summary.py`)

All runs use the gen8-trained Laya opponent model unless stated. Settings: depth-2 expectimax, HP leaf, vs PokéChamp's AbyssalPlayer, gen8, dynamax off, 20-battle chunks. Win-rate CIs are 95% Wilson. "partial" means the arm is still running or was stopped; those counts come from the per-battle log.

### Battles
| item | agent (all vs Abyssal, gen8, PokéChamp protocol) | n | win % | 95% CI | s/turn mean | s/turn max | nodes/turn | forecasts/turn |
|---|---|---|---|---|---|---|---|---|
| B2 | gen8 Laya opp + HP leaf, depth 2 (headline; first 100 from the day run) | 200 | 56.5 | 50-63 | 4.07 | 11.0 | 69 | 15 |
| B1 | same, depth 1 | 0 | — | — | — | — | — | — |
| B1 | same, depth 3 | 0 | — | — | — | — | — | — |
| B6 | PokéChamp's own OneStepPlayer vs Abyssal (protocol check; published 44%) | 0 | — | — | — | — | — | — |
| B5 | uniform opponent model (forecaster ablation), depth 2 | 0 | — | — | — | — | — | — |
| B4 | overconfident Laya (logits x3), depth 2 | 0 | — | — | — | — | — | — |
| B4 | overconfident Laya (logits x3), depth 1 | 0 | — | — | — | — | — | — |
| B4 | overconfident Laya (logits x3), depth 3 | 0 | — | — | — | — | — | — |
| B3 | wider depth-2 search (opp mass .99, caps 4/3, chance .95x5/.85x3) | 0 | — | — | — | — | — | — |
| L1 | leaf = HP balance + 0.3 per Pokémon alive, depth 2 | 0 | — | — | — | — | — | — |
| L2 | leaf = fine-tuned Laya P(win), depth 2 | 0 | — | — | — | — | — | — |
| — | *published:* PokéChamp GPT-4o / Llama-3.1-8B / PokéLLMon / One-Step Lookahead | — | 70 / 64 / 56 / 44 | — | — | — | — | — |

### Forecasting (gen8; same recipe as the day run: top 4 layers + head, RLCD loss, batch 4, temperature fitted on validation)
| item | gen8 Laya opponent model | gen8 bot test: acc / NLL / ECE (n) | Abyssal real moves: acc / NLL / ECE (n=1,963) | train time |
|---|---|---|---|---|
| - | gen8 Laya + history, 10k rows (reference) | 0.796 / 0.542 / 0.018 (3754) | 0.754 / 0.582 / 0.027 | — |
| G1 | 1k training rows | not run / failed | — | — |
| G1 | 3k training rows | not run / failed | — | — |
| G1 | 30k training rows | not run / failed | — | — |
| G2 | no history, 10k rows | not run / failed | — | — |
| G3 | laya-multilingual 322M, 10k rows | not run / failed | — | — |
| G4 | seed 1, 10k rows | not run / failed | — | — |
| G5 | full fine-tune (all layers), 10k rows | not run / failed | — | — |

L2 P(win) model: not trained yet.

Latency, single process, ms per opponent forecast:
- laya 421M (gen9 ckpt, day run): batch 1: 84.3 ms, batch 4: 45.2 ms, batch 16: 39.3 ms, batch 32: 37.5 ms, batch 64: 36.3 ms

### Item 0: error analysis of the gen8 Laya opponent model (figures in `figures/`)
- **held-out gen8 bot battles** (n=3754): top-1 0.796, top-2 0.941, top-3 0.982 (uniform top-1 0.340). By turn: turn 1-5 0.89 (n=689), turn 6-15 0.81 (n=1628), turn 16-30 0.75 (n=1076), turn 31+ 0.71 (n=361). By # options: 2 options 0.93 vs chance 0.50, 3 options 0.84 vs chance 0.33, 4 options 0.72 vs chance 0.25, 5-6 options 0.57 vs chance 0.19, 7+ options 0.54 vs chance 0.14. Actual attacks 0.82 (n=3634), actual switches 0.00 (n=120); P(switch) Brier 0.0284, AUROC 0.8747.
- **Abyssal's real moves** (n=1963): top-1 0.754, top-2 0.935, top-3 0.992 (uniform top-1 0.344). By turn: turn 1-5 0.81 (n=345), turn 6-15 0.75 (n=765), turn 16-30 0.76 (n=614), turn 31+ 0.69 (n=239). By # options: 2 options 0.86 vs chance 0.50, 3 options 0.75 vs chance 0.33, 4 options 0.62 vs chance 0.25, 5-6 options 0.76 vs chance 0.20. Actual attacks 0.76 (n=1953), actual switches 0.00 (n=10); P(switch) Brier 0.0056, AUROC 0.8571.
- Laya almost never ranks "switch" first. Actual switches are rare among scorable turns (most switches go to unseen Pokémon and are unscorable), and top-1 accuracy on them is 0. The P(switch) probabilities are still informative (AUROC above).
- Figures: `figures/reliability_laya_gen8.png` (top-1 confidence and P(switch) reliability), `figures/accuracy_breakdown_laya_gen8.png`.

### Queue log (tail)
    20:14 queue start
    20:14 start B2 layah8_hp_d2 n=100 
    20:38 queue stopped by user request; B2 (running) will be recorded when it finishes; no further jobs
    21:19 end B2 layah8_hp_d2 :: 53/100 this batch; pooled with the day run 113/200
<!-- NIGHT:END -->

## Autoresearch (overnight 2026-09-26/27; loop in `autoresearch/`, spec `autoresearch/program.md`)

One job at a time, peak about 4.7 GB, zero API spend, no LLMs. The dev opponent is SimpleHeuristicsPlayer (gen8, no Dynamax). The held-out opponent is PokéChamp's Abyssal (gen8, PokéChamp protocol, 20-battle chunks). CIs are 95% Wilson.

### Bottom line
- **Lookahead depth is a large, solid effect on the held-out opponent.** Going from depth 1 to depth 2 adds 13-20 points with every opponent model (table below; n = 1000 per cell for the free models). Depth 1 (about 42%) is close to PokéChamp's published One-Step Lookahead (44%), a sanity check on the protocol.
- **The loop's kept changes did not transfer.** The final strategy (switch cost 0.02 plus forecast temperature 0.3) is 45.0% on dev (131/291) vs 41.2% for the baseline (66/160), which is not significant. On the held-out Abyssal test it scores 52.5% [45.6-59.3] (n=200), vs 56.5% [49.6-63.2] (n=200) for the baseline. There is no held-out gain.
- **Forecast accuracy does not convert into wins at depth 2.** On Abyssal's real moves (1,963 turns), Laya is 75.4% top-1 and the free damage-softmax heuristic is 48.9%. With the same search, the heuristic model still plays at least as well (58.4% vs 52.5%), and even a uniform opponent model reaches 55.5%. The bottleneck is elsewhere: the approximate simulator and leaf, and shallow depth (depth 3 hurts, see below).

### Held-out and measurement runs vs Abyssal
All runs use the final strategy file; only the opponent model or depth varies. None of these results was used to choose a strategy.

| opponent model | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| Laya (gen8-trained), final strategy | 40/119 = 33.6% [25.8-42.5] | **105/200 = 52.5% [45.6-59.3]** (held-out test) | — (too slow) |
| free damage-softmax heuristic | 424/1000 = 42.4% [39.4-45.5] | 584/1000 = 58.4% [55.3-61.4] | 518/1000 = 51.8% [48.7-54.9] |
| uniform | 422/1000 = 42.2% [39.2-45.3] | 555/1000 = 55.5% [52.4-58.6] | — |
| *reference:* Laya baseline strategy (day and overnight runs) | — | 113/200 = 56.5% [49.6-63.2] | — |

- **Laya depth 1** stopped at 119 games: 100 in the first run, then 19 before the Abyssal process crashed inside a battle. The crash was a PokéChamp `AttributeError: 'NoneType' object has no attribute 'boosts'` in `_stat_estimation`, and the chunk then hung. The run was killed at wrap-up. A planned temperature-1.0 heuristic run never started.
- **Speed.** The Laya arms take about 1.9 s per turn on average (p95 about 3 s). The free opponent models take under 0.05 s per turn, so 1000 games of those take 8-14 minutes.

### Dev curve (screen 80, confirm 80; keep if pooled beats best by >= 3)
| exp | idea | dev result | status | best so far |
|---|---|---|---|---|
| 000 | baseline (headline config) | 66/160 = 41.2% | keep | 41.2 |
| 001 | depth 3, heuristic opponent at the 3rd ply | 24/80 = 30.0% | discard | 41.2 |
| 002 | leaf + alive, status and matchup terms | 32/80 = 40.0% | discard | 41.2 |
| 003 | root switch cost 0.02 | 71/160 = 44.4% | keep | 44.4 |
| 004 | + forecast temperature 0.5 | 39/80 = 48.8% | discard (below screen bar) | 44.4 |
| 005 | + minimax blend 0.3 | 32/80 = 40.0% | discard | 44.4 |
| 006 | + forecast temperature 0.3 | 79/160 = 49.4% | keep | 49.4 |
| 007 | + adaptive depth 3 (<= 30 forecasts) | 32/67, timed out | fail | 49.4 |
| 008 | + our actions kept at depth 1: 2 -> 4 | 37/80 = 46.3% | discard | 49.4 |
| 009 | temperature 0.15 | 35/80 = 43.8% | discard | 49.4 |
| 010 | switch cost 0.04 | 32/80 = 40.0% | discard | 49.4 |
| M3 | 131 more games of 006 | 52/131 = 39.7% | measurement | 006 pooled = 131/291 = **45.0%** |

**Winner's curse.** Exp 006's 49.4% came from being picked as the best of several noisy screens. With more games it fell to 45.0%.

**Fast knob sweeps.** These used the free heuristic opponent model on dev, with 600-1500 games per setting (details in `autoresearch/notes.md`). No leaf or search knob changed the win rate by more than about 2.5 points: alive, status, matchup and boost terms; `OUR_K`; wider opponent and chance pruning; switch cost. Two things did matter: depth 1 vs 2 (30.0% vs 43.5%), and forecast sharpening (39.2% at temperature 1.0 vs 43.5% at 0.3). On dev, the opponent model itself mattered only a little: Laya 45.0% (n=291), heuristic 43.5-44.2%, uniform 42.5%.

### Best strategy vs baseline (diff, behaviour only)
`autoresearch/snapshots/final_heldout_strategy.py` (identical to `exp_006_strategy.py`) differs from `exp_000_strategy.py` in two active settings:
- `SWITCH_COST = 0.02`: 0.08 on the 0-4 Q scale is subtracted from each of our voluntary switches at the root. It stands in for entry hazards and lost tempo, which the simulator doesn't model.
- `OPP_TEMP = 0.3`: Laya's opponent distribution is sharpened (p^(1/0.3), renormalised) before pruning and expectation.

All other added knobs are off by default, and with them at their defaults the file matches the baseline's choices and Q-values on 249/249 logged states (`check_equiv.py`).

### Full `autoresearch/results.tsv`
```
exp	dev_wins	dev_n	dev_rate	status	p95_turn_s	description
000	66	160	0.4125	keep	3.72	baseline: depth-2 expectimax, gen8 Laya opp, HP leaf (screen 34/80, confirm 32/80)
001	24	80	0.3000	discard	3.70	depth 3: Laya forecasts at levels 0-1, damage-softmax heuristic at level 2
002	32	80	0.4000	discard	4.13	leaf + 0.3 per Pokemon alive + status penalties + 0.3 active matchup
003	71	160	0.4437	keep	3.72	root switch cost 0.02 (screen 38/80, confirm 33/80)
004	39	80	0.4875	discard	3.08	best + opponent forecast temperature 0.5 (sharper)
005	32	80	0.4000	discard	3.51	best + minimax blend lambda 0.3
006	79	160	0.4938	keep	2.67	switch cost + opponent forecast temperature 0.3 (screen 41/80, confirm 38/80)
007	32	67	0.4776	fail	5.64	best + adaptive depth 3 when the extra ply needs <=30 forecasts (hit 30-min timeout at 67 games)
008	37	80	0.4625	discard	2.79	best + our actions kept at depth 1 widened 2 -> 4
009	35	80	0.4375	discard	2.58	best with forecast temperature 0.15 instead of 0.3
010	32	80	0.4000	discard	2.60	best with switch cost 0.04 instead of 0.02
M1u	170	400	0.4250	measure	0.01	measurement: best (006) with a uniform opponent model instead of Laya
M2h	174	400	0.4350	measure	0.01	measurement: best (006) with the free damage-softmax heuristic opponent model
M3best	52	131	0.3969	measure	2.72	measurement: 160 more games of best (006), hit 30-min cap at 131; pooled with 006 = 131/291 = 45.0%
```

### What this means for the abstract (honest)
- **Supported.** An engine-style depth-2 expectimax with a small, fast, non-LLM opponent forecaster beats one-step play by 13-20 points against Abyssal, and lands on par with PokéLLMon (56%). It runs at about 2 s per turn on a laptop with no API cost.
- **Not supported.** The claim that more accurate or calibrated forecasts improve play. Laya is much more accurate than the heuristic (75% vs 49% top-1), yet plays no better, and a uniform model is within about 3 points. Depth 3 is worse than depth 2 in this simulator.
