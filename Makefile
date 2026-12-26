# Balatro Meta: everything you run on the PC is a target here. See RUNNING.md.
#
# The Python environment and the Rust build live on the WSL disk (fast); the repo can stay on a Windows drive.

SHELL := /bin/bash
# Make cargo and uv reachable even from non-login shells (e.g. `wsl make smoke` in PowerShell).
export PATH := $(HOME)/.cargo/bin:$(HOME)/.local/bin:$(PATH)
VENV ?= $(HOME)/.venvs/balatro-meta
PY := $(VENV)/bin/python
export CARGO_TARGET_DIR ?= $(HOME)/.cache/balatro-meta/target
CARGO ?= cargo
LUAJIT ?= luajit
STRESS ?= 40
FORCE ?=
FORCE_FLAG := $(if $(FORCE),--force,)
WATCH ?= 1
JOB_FLAGS := $(FORCE_FLAG) $(if $(filter 0,$(WATCH)),--no-watch,)

.DEFAULT_GOAL := help
.PHONY: help setup setup-gpu build test doctor sync status smoke rng-check rng-game rng-fixtures rng-stress fmt lint bench baseline teacher teacher-data value-net teacher-learned learned teacher-moves train eval-net teacher-data-2 value-net-2 teacher-learned-2 learned-2 teacher-ensemble teacher-stakes teacher-exam watch watch-mod record-me compare-me diagnose-control look pack-audit green-bench league rule1 multipliers offers smoke-learner smoke-learner-2 smoke-learner-3 smoke-learner-2-extend smoke-learner-4 smoke-learner-5 smoke-learner-6 preflight preflight-quick recheck check-saved diagnose

help:  ## List the commands
	@grep -hE '^[a-z0-9%-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/; s/%/N/' | expand -t 19

setup:  ## Create or update the Python environment and build the engine (Python 3.12, on the WSL disk)
	@command -v uv >/dev/null || { echo "uv is missing: run bash bootstrap.sh"; exit 1; }
	@command -v cargo >/dev/null || { echo "Rust is missing: run bash bootstrap.sh"; exit 1; }
	@test -x $(PY) || uv venv --quiet --python 3.12 $(VENV)
	uv pip install --quiet --python $(PY) -e ".[dev]"
	@echo "Python environment ready at $(VENV)"

setup-gpu:  ## Install PyTorch with CUDA for the RTX 4070 Ti (used from phase 4)
	uv pip install --quiet --python $(PY) torch --index-url https://download.pytorch.org/whl/cu128
	$(PY) -c "import torch; ok = torch.cuda.is_available(); print('PyTorch', torch.__version__, '| CUDA', ok, '|', torch.cuda.get_device_name(0) if ok else 'no GPU visible')"

build:  ## Rebuild the Rust engine module after a code change (jobs do this themselves)
	VIRTUAL_ENV=$(VENV) $(PY) -m maturin develop --release --uv

test: build  ## Run all tests, Rust and Python (the engine module rebuilt first, so Python tests see today's engine)
	$(CARGO) test --release
	$(PY) -m pytest -q -p no:cacheprovider

doctor:  ## Check this machine and print a pass/warn/fail table
	$(PY) scripts/doctor.py

sync:  ## Fast-forward to the latest code bundle in .sync/update.bundle
	$(PY) scripts/jobs.py sync

status:  ## Show which job steps are done
	$(PY) scripts/jobs.py status

smoke:  ## Two-minute check that the build, the tests and the job runner work end to end
	$(PY) scripts/jobs.py run smoke $(JOB_FLAGS)

rng-check:  ## Phase 1 gate: the Rust RNG against LuaJIT and the game's own lua51.dll, 2.4M cases each (a few minutes)
	$(PY) scripts/jobs.py run rng-check $(JOB_FLAGS)

bench:  ## Phase 1 gate: engine speed on all threads, in Rust and through Python (about two minutes)
	$(PY) scripts/jobs.py run bench $(JOB_FLAGS)

baseline:  ## The number to beat: the greedy bot plays a million runs on all threads (about 20 minutes; make watch shows it)
	$(PY) scripts/jobs.py run baseline $(JOB_FLAGS)

teacher:  ## The teacher bot (every decision by value) plays 12,000 runs (about 50 minutes; make watch shows it)
	$(PY) scripts/jobs.py run teacher $(JOB_FLAGS)

teacher-data:  ## Learned value 1/3: the teacher plays 20,000 new runs, every position it values recorded (about 1.5 hours)
	$(PY) scripts/jobs.py run teacher-data $(JOB_FLAGS)

value-net:  ## Learned value 2/3: train the value network on the GPU from that recording (about 15 minutes)
	$(PY) scripts/jobs.py run value-net $(JOB_FLAGS)

teacher-learned:  ## Learned value 3/3: the teacher without the network and with it at three weights, 5,000 runs each (about 1.5 hours)
	$(PY) scripts/jobs.py run teacher-learned $(JOB_FLAGS)

teacher-moves:  ## The network's lessons: the teacher plays 10,000 new runs, every move recorded (about 45 minutes)
	$(PY) scripts/jobs.py run teacher-moves $(JOB_FLAGS)

train:  ## The network: copies the teacher, then PPO on the GPU for 8 hours (resumable; make watch shows it)
	$(PY) scripts/jobs.py run train $(JOB_FLAGS)

learned:  ## The three learned-value jobs in a row (about 3.5 hours)
	@$(MAKE) --no-print-directory teacher-data
	@$(MAKE) --no-print-directory value-net
	@$(MAKE) --no-print-directory teacher-learned

eval-net:  ## The trained network's best version plays the usual 5,000 seeds with its likeliest moves (about 5 minutes)
	$(PY) scripts/jobs.py run eval-net $(JOB_FLAGS)

teacher-data-2:  ## Learned value round 2, 1/3: the teacher with round 1's value plays 25,000 new runs, recorded (about 1.75 hours)
	$(PY) scripts/jobs.py run teacher-data-2 $(JOB_FLAGS)

value-net-2:  ## Learned value round 2, 2/3: train the round-2 value network on the GPU (about 15 minutes)
	$(PY) scripts/jobs.py run value-net-2 $(JOB_FLAGS)

teacher-learned-2:  ## Learned value round 2, 3/3: the teacher with the round-2 value at two weights, 5,000 runs each (about 45 minutes)
	$(PY) scripts/jobs.py run teacher-learned-2 $(JOB_FLAGS)

learned-2:  ## Round 2 of the learned value: the three jobs in a row (about 2.75 hours)
	@$(MAKE) --no-print-directory teacher-data-2
	@$(MAKE) --no-print-directory value-net-2
	@$(MAKE) --no-print-directory teacher-learned-2

teacher-data-%:  ## Learned value round N (3 and later), 1/3: the best teacher, precise, records 25,000 new runs (about 1.75 hours)
	$(PY) scripts/jobs.py run teacher-data-$* $(JOB_FLAGS)

value-net-%:  ## Learned value round N, 2/3: the round's value network, on its recording and the round before's (GPU; minutes)
	$(PY) scripts/jobs.py run value-net-$* $(JOB_FLAGS)

teacher-learned-%:  ## Learned value round N, 3/3: the teacher with the round's value, and all rounds' together at two weights (about 1 hour)
	$(PY) scripts/jobs.py run teacher-learned-$* $(JOB_FLAGS)

learned-%:  ## Round N of the learned value, the three jobs in a row: make learned-3, then learned-4... (round 11 on: recorded by the champion in 5 parts, about 19 hours, then 2 trainings and 3 screens, about 5.5)
	@$(MAKE) --no-print-directory teacher-data-$*
	@$(MAKE) --no-print-directory value-net-$*
	@$(MAKE) --no-print-directory teacher-learned-$*

teacher-ensemble:  ## The teacher with rounds 1 and 2's networks together, at weights 1 and 1.5, on the usual 5,000 seeds (about 40 minutes)
	$(PY) scripts/jobs.py run teacher-ensemble $(JOB_FLAGS)

diagnose-control:  ## Every lost blind of the newest recording played again 8 times at the usual samples and 8 at 4x: what deeper search adds over luck (minutes)
	$(PY) scripts/jobs.py run diagnose-control $(JOB_FLAGS)

look:  ## The gate before a long run: 400 Green and 400 White runs of the bot as it now plays, tallied, the bars printed pass or fail, the runs kept for the viewer (about 30 minutes)
	$(PY) scripts/jobs.py run look $(JOB_FLAGS)

pack-audit:  ## What the bot thinks each pack is worth where it could open one, in its own dollars (300 Green runs with the shop audit; about 20 minutes)
	$(PY) scripts/jobs.py run pack-audit $(JOB_FLAGS)

green-bench:  ## The build bench's validation: the base on 2,000 Green seeds with --bench (each build scored as each ante from 5 began; the final builds), read by bench_check.py (about 1.6 hours)
	$(PY) scripts/jobs.py run green-bench $(JOB_FLAGS)

multipliers:  ## The multiplier table (S, lab #33): a8e3 on 800 fresh Green seeds; at antes 5 and 7 each build is copied and changed once (levels, deck, seals, retrigger jokers, the best joker of each rarity, hands...), power and bench before and after; RUNS=20 for a pre-flight
	$(PY) scripts/multipliers.py --play $(if $(RUNS),--runs $(RUNS)) $(if $(NAME),--name $(NAME))

offers:  ## Offered and passed (S and B, lab #33): a8e3 on 1,000 fresh Green seeds; every shop row at antes 2 to 7 with each joker on offer read as a multiplier on the build, and which the run took (about 2 h)
	$(PY) scripts/offers.py --play $(if $(RUNS),--runs $(RUNS))

preflight:  ## Small checks that the learner's code is correct and smooth, at training's own size on the GPU (about 30-60 min): results/preflight.json
	$(PY) scripts/preflight.py

preflight-quick:  ## The same checks shrunk to run on a CPU in a minute or two
	$(PY) scripts/preflight.py --quick --cpu --out results/preflight-quick.json

smoke-learner-3:  ## The third smoke run (lab #38): as smoke-learner-2, with discard candidates (input layout 4) and smoke-2's brake (B: like for like), in models/policy/smoke-3; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-3 --max-updates 300 --hours 48 --report results/policy/smoke-3.json --dual-clip 0 --brake-kl raw

smoke-learner-4:  ## The fourth smoke run (lab #38, S): the brake fix (dual clip, clamped KL), discard candidates hidden (smoke-3 tied, not settled), 600 updates, in models/policy/smoke-4; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-4 --max-updates 600 --hours 96 --report results/policy/smoke-4.json --no-discard-cands

smoke-learner-6:  ## Post-audit smoke run: fixed Boss position reward, log-space card head, exact consumable targets, item-effect features, and ante 3-7 snapshot restarts (fresh, 600 updates)
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-6 --max-updates 600 --hours 96 --report results/policy/smoke-6.json --snapshot-prob 0.20 --snapshot-min-ante 3 --snapshot-max-ante 7 $(if $(MICRO),--micro $(MICRO),)

cloud-w256:  ## Rented 24GB+ GPU scale-up: 256-wide 6-layer transformer, 3,000 updates (~1.57B moves), annealed Ante 3-7 snapshots (0.20 -> 0.05), eval every 200 updates
	$(PY) scripts/train_policy.py ppo --dir models/policy/cloud-w256 --width 256 --layers 6 --heads 8 --max-updates 3000 --hours 96 --eval-every 200 --report results/policy/cloud-w256.json --snapshot-prob 0.20 --snapshot-prob-end 0.05 --snapshot-min-ante 3 --snapshot-max-ante 7 --micro $(or $(MICRO),1024)

imitate-w256:  ## Phase 1 warm-start: distill 25,000 champion White Stake runs (policy-11) into a 256-wide 6-layer Layout-4 transformer
	$(PY) scripts/train_policy.py imitate --data $$HOME/.cache/balatro-meta/data/policy-11/part-1,$$HOME/.cache/balatro-meta/data/policy-11/part-2,$$HOME/.cache/balatro-meta/data/policy-11/part-3,$$HOME/.cache/balatro-meta/data/policy-11/part-4,$$HOME/.cache/balatro-meta/data/policy-11/part-5 --out models/policy/imitate-w256-v11.pt --report results/policy/imitate-w256-v11.json --width 256 --layers 6 --heads 8 --epochs 4 --batch 1024 --micro $(or $(MICRO),512) --lr 6e-4 --win-weight 1.25 --bf16 --compile

ppo-w256-warm:  ## Phase 2 superhuman PPO: warm-start w256 L6 from imitate-w256-v11.pt with 15-update value warmup, gamma-blind 0.99, and annealed snapshots
	$(PY) scripts/train_policy.py ppo --dir models/policy/ppo-w256-v11 --init models/policy/imitate-w256-v11.pt --value-warmup 15 --init-beta 1.0 --lr 5e-5 --lr-rule-at 0 --gamma-blind 0.99 --max-updates $(or $(UPDATES),1000) --hours 48 --eval-every 100 --report results/policy/ppo-w256-v11.json --snapshot-prob 0.15 --snapshot-prob-end 0.05 --snapshot-min-ante 3 --snapshot-max-ante 7 --micro $(or $(MICRO),256) --bf16

full-w256:  ## Phase 2b full-game White Stake PPO (fp32+TF32 for zero act/learn KL noise): unlock BuyAndUse + RerollBoss + blind skips, mask MoveCard spam, cosine LR + entropy decay
	$(PY) scripts/train_policy.py ppo --dir models/policy/full-w256 --init $(or $(INIT),models/policy/ppo-w256-v11/eval-000200.pt) --full-actions --no-move-card --skips --value-warmup 10 --lr 4e-5 --lr-end 1e-5 --ent-coef 0.002 --ent-coef-end 0.0005 --shop-ent-mult 2.0 --lr-rule-at 0 --gamma-blind 0.99 --max-updates $(or $(UPDATES),1000) --hours 48 --eval-every 100 --report results/policy/full-w256.json --snapshot-prob 0.10 --snapshot-prob-end 0.03 --snapshot-min-ante 3 --snapshot-max-ante 7 --micro $(or $(MICRO),256)

gold-transfer-w256:  ## Higher-stake multi-stake transfer (Green..Gold, fp32+TF32) with full actions, skips, MoveCard masked, stake conditioning, cosine LR + entropy decay
	$(PY) scripts/train_policy.py ppo --dir models/policy/gold-w256 --init $(or $(INIT),models/policy/full-w256/eval-000200.pt) --full-actions --no-move-card --skips --stakes $(or $(STAKES),3,4,5,6,7,8) --init-beta 1.0 --value-warmup 15 --lr 3e-5 --lr-end 1e-5 --ent-coef 0.002 --ent-coef-end 0.0006 --shop-ent-mult 2.0 --lr-rule-at 0 --gamma-blind 0.99 --rollback-drop 2.5 --max-updates $(or $(UPDATES),1500) --hours 72 --eval-every 100 --report results/policy/gold-w256.json --snapshot-prob 0.15 --snapshot-prob-end 0.05 --snapshot-min-ante 3 --snapshot-max-ante 7 --micro $(or $(MICRO),256)

rft-gold:  ## Fair-play Rejection-Sampled Self-Imitation (RFT): harvest winning 400k runs, KL-regularized fine-tune, and paired Gold A/B gate (MODEL=models/policy/gold-p2-w256/latest.pt)
	$(PY) scripts/rft_policy.py harvest --model $(or $(MODEL),models/policy/gold-p2-w256/latest.pt) --out $$HOME/.cache/balatro-meta/rft/gold-r1 --stakes $(or $(STAKES),6,7,8,8) --target-wins $(or $(WINS),3000) --max-runs $(or $(MAX_RUNS),60000) --temp $(or $(TEMP),1.05) --full-actions --no-move-card --skips
	$(PY) scripts/rft_policy.py train --init $(or $(MODEL),models/policy/gold-p2-w256/latest.pt) --data $$HOME/.cache/balatro-meta/rft/gold-r1 --out models/policy/gold-rft-r1.pt --report results/policy/gold-rft-r1.json --epochs 2 --lr 2e-5 --lr-end 5e-6 --kl-coef 0.5 --stake-weights 6:1.0,7:1.5,8:2.5
	$(PY) scripts/rft_policy.py compare --base $(or $(MODEL),models/policy/gold-p2-w256/latest.pt) --cand models/policy/gold-rft-r1.pt --stake 8 --runs 1000 --full-actions --no-move-card --skips --out results/policy/gold-rft-r1-ab.json

cloud-w384:  ## Rented 40GB+ GPU scale-up: 384-wide 6-layer transformer, 4,000 updates (~2.1B moves), annealed Ante 3-7 snapshots (0.20 -> 0.05), eval every 200 updates
	$(PY) scripts/train_policy.py ppo --dir models/policy/cloud-w384 --width 384 --layers 6 --heads 8 --max-updates 4000 --hours 96 --eval-every 200 --report results/policy/cloud-w384.json --snapshot-prob 0.20 --snapshot-prob-end 0.05 --snapshot-min-ante 3 --snapshot-max-ante 7 --micro $(or $(MICRO),1024)

diagnose-policy:  ## Policy post-mortem: paired eval diff + strategy health + Round-vs-Shop bottleneck decomposition (MODEL=models/policy/smoke-6/eval-000600.pt)
	$(PY) scripts/diagnose_policy.py $(if $(MODEL),--model $(MODEL),--model models/policy/smoke-6/eval-000600.pt) $(if $(BASE),--compare $(BASE),) $(if $(RUNS),--runs $(RUNS),)

policy-search:  ## Fair-play neural search benchmark on a trained policy checkpoint (MODEL=... CRITIC=... RUNS=500)
	BM_RULES=1 $(PY) scripts/az_search.py --model $(or $(MODEL),models/policy/gold-h12-late-271-p2/eval-000060.pt) $(if $(CRITIC),--critic-model $(CRITIC),) --runs $(or $(RUNS),500) --compare-greedy

smoke-learner-5:  ## The fifth smoke run (lab #38): smoke-3's recipe (discard candidates shown) with the brake fix (dual clip, clamped KL), 600 updates, in models/policy/smoke-5; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-5 --max-updates 600 --hours 96 --report results/policy/smoke-5.json

smoke-learner-2-extend:  ## Smoke-2 on to 600 updates (S, lab #38), its layout-3 checkpoint loaded with the discard candidates hidden, with its own brake; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-2 --max-updates 600 --hours 48 --report results/policy/smoke-2.json --dual-clip 0 --brake-kl raw

smoke-learner-2:  ## The second smoke run (lab #38): as smoke-learner, with play candidates, the rate brake and lambda 0.99, in models/policy/smoke-2; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke-2 --max-updates 300 --hours 48 --report results/policy/smoke-2.json

smoke-learner:  ## Stage 0's smoke run (S, lab #38): the learner from scratch, 2M weights, White, 300 updates of 4,096 x 128 (about 157M moves, 5 h), evaluated on 10,000 seeds at updates 100, 200, 300; resumable
	$(PY) scripts/train_policy.py ppo --dir models/policy/smoke --max-updates 300 --hours 48 --report results/policy/smoke.json

rule1:  ## Rule 1 (lab #34): the -d5 base, a8e3 and 4579 replay generation 2's block A and W the wall's first 200 seeds; every run must end where it did (about 45 minutes)
	$(PY) scripts/rule1.py

league:  ## One league generation (lab #33): 40 strategies and the base on 200 fresh Green seeds, cut by bound, the best 12 to 1,000 seeds, the best 4 to 4,000; resumable (GEN=0, 1, ...; STOP=1 stops after block B)
	$(PY) scripts/league.py --gen $(or $(GEN),0) $(if $(STOP),--stop-after $(STOP))

check-saved:  ## Saved real-game differences played again through today's checks in the real game (FILES="a.json b.json"; seconds each)
	$(PY) scripts/check_saved.py $(FILES)

recheck:  ## Every difference the real-game checks saved, replayed on today's engine: fixed or still open (seconds)
	$(PY) scripts/recheck.py --out results/checks-recheck.json

diagnose:  ## Where the champion's runs are lost and why: the newest recording replayed, a quarter of the lost blinds played again with deeper search (about 15 minutes)
	$(PY) scripts/jobs.py run diagnose $(JOB_FLAGS)

teacher-stakes:  ## The best teacher at every stake, White to Gold, 2,000 seeds each (about 1.5 hours)
	$(PY) scripts/jobs.py run teacher-stakes $(JOB_FLAGS)

teacher-exam:  ## The best teacher there is on the exam's 8,000 seeds, used for nothing else: the headline number (about 4.5 hours at the champion's budget)
	$(PY) scripts/jobs.py run teacher-exam $(JOB_FLAGS)

SPEED ?= 1
PORT ?= 8790
CHECKS ?= 1
watch: build  ## Watch the running job live in your browser: its numbers and one run up close (setup: RUNNING.md)
	$(PY) scripts/watch.py --speed $(SPEED) --port $(PORT) $(if $(filter 0,$(CHECKS)),--no-checks,)

watch-mod:  ## (Re)install the companion mod into your Balatro Mods folder (make watch does it too)
	$(PY) scripts/watch.py --install-mod

record-me: build  ## Record your own Red Deck runs as you play them (STAKE=green: that stake, White by default; SPEED=fast: 10x; SEEDS=a,b: these seeds first)
	$(PY) scripts/record_me.py --speed $(if $(filter command line environment,$(origin SPEED)),$(SPEED),4) $(if $(SEEDS),--seeds $(SEEDS)) $(if $(STAKE),--stake $(STAKE))

compare-me: build  ## Set each decision of your recorded runs against the best teacher's (report in .sync/me/)
	$(PY) scripts/compare_me.py

rng-game:  ## (dev) Only the game-runtime part of rng-check, outside the job runner
	$(PY) scripts/rng_game.py --scale 200

rng-fixtures:  ## (dev) Regenerate the committed LuaJIT reference fixture
	$(LUAJIT) reference/rng_reference.lua > tests/fixtures/rng/reference.tsv

rng-stress:  ## (dev) Compare the RNG with LuaJIT on STRESS x the committed cases
	$(LUAJIT) reference/rng_reference.lua $(STRESS) > /tmp/bm_rng_stress.tsv
	BM_RNG_FIXTURE=/tmp/bm_rng_stress.tsv $(CARGO) test --release -p bm-rng --test luajit_fixtures -- --nocapture
	@rm -f /tmp/bm_rng_stress.tsv

fmt:  ## (dev) Format the Rust code
	$(CARGO) fmt --all

lint:  ## (dev) Check formatting and clippy
	$(CARGO) fmt --all -- --check
	$(CARGO) clippy --all-targets -- -D warnings
