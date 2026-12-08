# Transfer Learning Between Interactive Reasoning Agents in ARC-AGI-3

Bachelor Semester Project 3 (BSP3) at the University of Luxembourg, by Can Yıldız and Nina, supervised by Matteo Magnini.

## The idea

In ARC-AGI-3 an agent starts a game without knowing the rules or the goal. It tries actions, watches what changes and works the game out as it plays. When the next game starts, everything it figured out is usually gone.

We want to know whether that knowledge can be passed on. A first agent plays a game and writes down what it learned: which objects matter, how they move, what seems to finish a level. The next agent reads those notes before playing a related task, usually the next level or a game with similar rules, then adds what it learns itself. A third agent gets the notes of both. Over 3 to 10 tasks this becomes a chain of agents, each starting from what the previous ones left behind.

Two questions drive the project. Do later agents need fewer actions and model calls? And does it matter how the knowledge is written down?

## How we test it

We pick one model and one game. The model first plays each level on its own, knowing only the game ID, the level and the list of actions. Then it plays the same levels as a chain, and what it learned on level j goes to level j+1, j+2 and so on. Every agent in a chain uses the same model, and we repeat the whole thing with each of our three models.

Each later agent plays its task once under each of four conditions:

| Condition | What the agent gets |
|---|---|
| Baseline | nothing |
| Full trajectory | every observation and action of the earlier agents |
| Notes | notes on the game's rules, in plain language |
| Ontology | the same knowledge as facts in a small OWL ontology |

The full trajectory is a control: without it, an improvement could just mean a longer prompt. Notes and facts hold general rules only, so an agent can't copy a solution. Later agents always play a different task from the earlier ones, because replaying the same level with someone else's moves would be copying too. Each run has an action budget, by default three times the human baseline for that level. For every run we record success, actions, model calls, tokens and time.

## How it works

A grounding step turns each game frame into symbols (objects, positions, what changed) and passes them on as JSON. A language model reads that state and picks the next action. The agent only talks to an oracle interface, so any other subsymbolic model could take its place.

Most games draw a move counter or a status bar on top of the board, and it changes on every action. Grounding reads that layer from the game engine and reports it apart from the board. Otherwise a move that hits a wall would still look like it changed something. This needs the offline games, and every model and condition gets the same input.

Knowledge that moves between agents stays symbolic. Before a fact enters the ontology, a judge checks it against what the agent actually observed, and flags notes that give away a solution.

## Models

Three models run the experiment: MiniMax M3.1 Flash, Gemma 4 31B and Qwen 3.5 9B, the small one. MiniMax uses NVIDIA's free endpoint with thinking turned off, Gemma runs on EvrenLLM, and Qwen runs on the university's HPC cluster over an SSH tunnel. A chain never mixes models. Its agents play and write their notes with the chain's model, and the judge runs on MiniMax by default.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Add your ARC-AGI-3 key (from [arcprize.org/platform](https://arcprize.org/platform)) and model API keys to `.env`. Running Qwen also needs an HPC account (see `docs/HPC.md`).

## Usage

Start the project and open the live monitor:

```bash
python start.py
```

The monitor shows the board and the model calls of the active run, and you can open older runs from the list. To start a chain, pick the model, the game, a starting level and how many levels to play. Pick the judge, the conditions and an optional budget, then press Start. The model plays every level without knowledge first, then runs the chain once per transfer condition. Stop ends the whole chain.

The results table at the bottom covers the chain of the run on screen. It has one row per level and one column per condition, and each cell says whether the level was won, with the number of actions and model calls. The first level is played once and shared by all conditions, and the last row adds up the later levels.

![Live monitor after a short two level tu93 chain with Gemma: chain controls at the top, the game board and the API and agent log in the middle, and the results table at the bottom](docs/images/monitor.png)

Run the tests (mock answers, no API keys):

```bash
uv run python -m unittest discover -s tests -v
```

Run the level experiment for one model (`--resume` skips runs that already finished), then repeat it with `--model qwen` and `--model minimax`:

```bash
uv run python scripts/run_experiment.py --suite levels --model gemma --dry-run
uv run python scripts/run_experiment.py --suite levels --model gemma --resume --continue-on-error
```

Collect the logged runs into `runs/results_summary.csv` and `runs/results_summary.md`:

```bash
uv run python scripts/summarize_runs.py
```

Settings live in `configs/`, prompts in `prompts/`, and the code in `bsp3/`.
