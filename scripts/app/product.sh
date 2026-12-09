# The product: the one place that names the current best checkpoint, value net and search settings.
# Source it (`. scripts/app/product.sh`) in jobs that play "the product"; job scripts of past runs keep their own paths as
# a record of what ran. History:
#   2026-10-14 P + hppo + value_p   0.606 vs ygo-agent (guardfix-20261014-1704)
#   2026-10-16 P + hppo + value_p2  0.629 vs ygo-agent, +2.0 pp paired over value_p (value-p2-20261015-2044; user:
#              "let's now just register the new value net as the default")
#   2026-10-21 + --ho 1 (honest override)  0.623 vs ygo-agent, -0.6 pp (SE 1.2) vs without, own-turn Maxx games
#              23% -> 16%, overrides 0.54 -> 0.10 (full-p-ho-20261021-1204; gate FAIL by 0.6 pp, user: "let's switch
#              to ho anyways")
#   2026-10-31 policy P -> Forge release r1 (P + 16 archetype specialists distilled): 0.624 vs ygo-agent, +0.1 pp
#              (SE 1.27) vs P on the 1,488 deals, +11.0 pp [+7.3, +14.7] on the 11 Forge archetypes (full-r1-20261030-1609
#              + full-p-fresh-20261031-0608; gate PASS, NOTEBOOK 2026-10-31 15:00; user: "Yes, make the changes")
#   2026-11-08 policy r1 -> X (window PPO, runs/window-ppo-20261108-0940 export-X): no-loss card vs P 0.516; product card
#              X + value_p2 0.624 vs ygo-agent, +2.3 pp [-1.3, +5.9] paired vs r1 on 744 of the 1,488 deals; X's own critic
#              -0.7 pp [-3.2, +1.9] vs value_p2, so value_p2 stays (product-x-20261108-2059, NOTEBOOK 2026-11-09 00:15;
#              user: "Let's go with option 1, it might be enough")
#   2026-11-11 policy X -> Y (cycle 1: 25 specialists distilled into X2, + 80 it league PPO; c1-league-20261111-0821
#              export-Y, observable-history net): segment gate FAIL on tsoj (+1.28 pp [-1.28, +4.08], need +3), no-loss vs
#              X 0.527 [0.509, 0.544], retention +7.01 pp, old archetypes -0.83 pp (c1-league-20261111-1057; prereg
#              amendment 8; user: "Let's adopt Y actually"). Search with Y and ONNX export are not yet validated.
#   2026-11-22 policy Y -> tw40 (human-PPO line, its 40th iteration, copied to
#              data/cache/wsp_tw40) and search -> belief search (G3, an internal preregistration): tsoj's belief
#              worlds with an UNKNOWN opponent list (the product prior), S1 trigger, 2 s per world, stop after a failed first
#              try. 0.542 [0.498, 0.586] vs ygo-agent, +9.1 pp [+5.4, +12.7] paired over tw40 alone (wsp-g3-20261122-1255).
#              The old search read the opponent's true list (unusable in a live duel). Needs the Rust core (YGO_CORE=rust,
#              _ygoenv_rs with -Dbelief=true). User: "tw40 + value_p2 + G3 search" (2026-11-22). The app still ships Y
#              (ONNX, C++ core, old search) until the shared-engine plan lands (docs/plans/2026-11-22-shared-product-engine.md).
#   2026-12-05 policy tw40 -> ppoB40 (H22k++ line: A100k BC + 40 it PPO, the human-PPO line's 40th iteration,
#              staged data/cache/ppoB40 with A100k's metrics.jsonl). Raw: paired h2h vs tw40 .538 (1,632 games), vs
#              ygo-agent .440 vs tw40 .437, human agreement .817 vs .768. Product card (an internal preregistration,
#              product-ppob40-20261205-2159, stream-only belief search, 744 paired ygo-agent deals): ppoB40 .599 vs tw40 .586,
#              +1.3 pp [-2.6, +5.2], rule (>= 0 and LB > -3 pp) PASS. User: "build the apk again with the new policy".
PRODUCT_NAME=ppoB40-belief  # one name for the bundle in docs, launchers and run tags
PRODUCT_CKPT=data/cache/ppoB40/best.pt
PRODUCT_CKPT_DIR=data/cache/ppoB40  # what launchers ship to the box (--data)
PRODUCT_VALUE=data/cache/value_p2/best.pt
PRODUCT_VALUE_DIR=data/cache/value_p2  # what launchers ship to the box (--data)
PRODUCT_ENV="YGO_CORE=rust"  # belief worlds are adopted Rust-core duels
# search_match args of the product's search: honest k4 s4 h1, det-tries 32, skip, conf-skip 0.9, ho, S1 trigger,
# belief worlds from the opponent-deck prior (the true list is never read)
PRODUCT_SEARCH="--honest 1 --det-tries 32 --det-fallback skip --horizon 1 --k 4 --samples 4 --conf-skip 0.9 --ho 1 --det-public 1 --value-observable 1 --root-reshuffle 1 --s1-table config/wsp/s1_lookup.json --opp-deck-prior data/cache/wsp_prior/public --world belief-adopt --belief-timeout 2 --belief-stop-first-fail 1"
PRODUCT_SEARCH_DATA="config/wsp data/cache/wsp_prior/public"  # what launchers ship besides the nets
# The previous product (Y + true-list search), kept for comparisons and for the app until the port:
PREV_CKPT=data/cache/y_league/best.pt
PREV_SEARCH="--honest 1 --det-tries 32 --det-fallback skip --horizon 1 --k 4 --samples 4 --conf-skip 0.9 --ho 1"
# Custom cards: the product reads these env vars when set (merged npz files covering the extra
# cards; see scripts/data/embed_cards.py --only-missing). Defaults = the stock files above.
#   YGO_EXTRA_CARDS : extra card dirs for the engine/DBs (engine/resources.py)
#   YGO_EMB         : merged card embeddings (search/product.py, search_match --emb, edopro host)
#   YGO_STRINGS     : merged effect-string table (model/policy_v3.py)
#   YGO_LUA         : merged lua_desc table (model/policy_v3.py)
