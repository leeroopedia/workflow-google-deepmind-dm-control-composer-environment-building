# Composer Environment Building

> Build custom reinforcement-learning environments by assembling reusable Entity, Arena, and Task components with the dm_control Composer framework.

## Overview

### What is this?

A step-by-step workflow for constructing custom RL environments using Google DeepMind's [dm_control](https://github.com/google-deepmind/dm_control) Composer framework. Instead of writing monolithic simulation code, you assemble environments from modular building blocks — physical objects (Entities), world containers (Arenas), and reward/termination logic (Tasks) — that the framework compiles into a fully functional `dm_env`-compatible environment.

### Why use this?

Building RL environments from scratch requires wiring together MJCF model loading, physics compilation, observation collection, episode resets, and the agent interface. The Composer framework handles all of this plumbing automatically. This workflow shows you exactly how to use it, with working code you can adapt for your own environments.

Without Composer, you would need to manually manage MJCF XML construction, observation buffering and scheduling, domain randomization hooks, and the `dm_env` step/reset protocol — error-prone work that this framework abstracts away.

### When to use this?

Use this workflow when you need to create a custom RL environment that goes beyond the pre-built Control Suite benchmarks. It is the right approach when your environment involves:

- Custom physical objects (robots, props, obstacles)
- Modular composition of entities that can be mixed and matched
- Multi-rate or delayed observations
- Domain randomization of visual or physical properties
- Custom reward functions and termination conditions

**Example use cases:**
- A robotic reaching task where a free-floating ball must navigate to a target
- A locomotion environment with randomized terrain and obstacle placement
- A manipulation task combining a robot arm, table, and graspable objects

---

## Quick Start

### Prerequisites

- Python 3.10+
- MuJoCo 3.0+ (installed automatically with `mujoco` pip package)
- A working OpenGL backend (EGL for headless servers, GLFW for desktops)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-deepmind-dm-control-composer-environment-building.git
cd workflow-google-deepmind-dm-control-composer-environment-building
pip install -r requirements.txt
```

For headless servers (no display), set the rendering backend:
```bash
export MUJOCO_GL=egl
```

### Basic Usage

```bash
# Run the full 6-step workflow with default settings
python scripts/build_environment.py

# Enable domain randomization
python scripts/build_environment.py --randomize --num_episodes 5

# Inspect environment specs
python scripts/inspect_specs.py

# Run a single episode with a random policy
python scripts/run_episode.py --seed 42 --time_limit 5
```

---

## Project Structure

```
workflow-google-deepmind-dm-control-composer-environment-building/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default parameters for all workflow steps
├── src/
│   ├── __init__.py
│   ├── entities/                  # Step 1: Physical objects with MJCF models
│   │   ├── __init__.py
│   │   ├── ball_entity.py         # Free-floating sphere entity
│   │   └── target_entity.py       # Visual-only goal indicator
│   ├── arenas/                    # Step 2: World containers
│   │   ├── __init__.py
│   │   └── empty_arena.py         # Flat ground with lighting and camera
│   ├── tasks/                     # Step 3: Reward, termination, episode logic
│   │   ├── __init__.py
│   │   └── reach_task.py          # Move ball to target, tolerance-based reward
│   ├── observables/               # Step 4: Observation configuration
│   │   ├── __init__.py
│   │   └── config.py              # Bulk enable/configure observable helpers
│   ├── variations/                # Step 5: Domain randomization
│   │   ├── __init__.py
│   │   └── randomizers.py         # Colour, size, and generic MJCF variations
│   └── utils/                     # Step 6: Assembly and episode utilities
│       ├── __init__.py
│       └── env_helpers.py         # make_environment, run_episode, inspect
├── scripts/                       # Entry points
│   ├── build_environment.py       # Full 6-step workflow
│   ├── inspect_specs.py           # Print action/observation specs
│   └── run_episode.py             # Run one episode with random policy
├── examples/                      # Standalone examples
│   ├── custom_entity_example.py   # How to create a custom Entity subclass
│   └── domain_randomization_example.py  # MJCFVariator usage
└── tests/
    ├── __init__.py
    └── test_environment.py        # Unit tests for all components
```

**Why this structure?** The directory layout mirrors the six Composer workflow steps — entities, arenas, tasks, observables, variations, and assembly utilities — so each directory corresponds to one conceptual step. This makes it straightforward to find, modify, or extend any part of the pipeline independently.

---

## Configuration

All default parameters live in `config/default.yaml`. CLI flags on the entry-point scripts override these values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `time_limit` | Episode time limit (seconds) | `10.0` |
| `seed` | Random seed (`null` = non-deterministic) | `null` |
| `spawn_range` | Half-extent of target spawn region (metres) | `1.0` |
| `success_threshold` | Ball-to-target distance for reward = 1.0 | `0.05` |
| `control_timestep` | Agent control interval (seconds) | `0.02` |
| `physics_timestep` | MuJoCo simulation timestep (seconds) | `0.002` |
| `randomize` | Enable domain randomization | `false` |
| `num_episodes` | Episodes to run | `3` |
| `max_steps_per_episode` | Safety step limit | `500` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six sequential steps, each corresponding to a module in `src/`:

1. **Define Entities** (`src/entities/`) — Create `Entity` subclasses that wrap MJCF models and expose observables. See `ball_entity.py` and `target_entity.py` for the pattern.

2. **Define Arena** (`src/arenas/`) — Subclass `composer.Arena` to set up ground plane, lighting, and cameras. `EmptyArena` provides a minimal starting point.

3. **Define Task** (`src/tasks/`) — Subclass `composer.Task` and implement `root_entity`, `get_reward()`, `should_terminate_episode()`, and episode lifecycle hooks. `ReachTask` demonstrates all of these.

4. **Configure Observables** (`src/observables/`) — Use `enable_observables()` and `configure_observables()` to control which sensor readings the agent receives, at what frequency, and with what buffering.

5. **Apply Domain Randomization** (`src/variations/`) — Use `MJCFVariator` with distributions like `Uniform` and `Normal` to randomize visual and physical properties at each episode reset.

6. **Assemble Environment** (`src/utils/`) — Pass the configured `Task` to `composer.Environment()` to get a standard `dm_env.Environment` ready for RL training.

### Advanced Options

```bash
# Custom spawn range and success threshold
python scripts/build_environment.py --spawn_range 2.0 --success_threshold 0.1

# Longer episodes with more steps
python scripts/build_environment.py --time_limit 30 --max_steps 2000 --num_episodes 10

# Reproducible runs
python scripts/build_environment.py --seed 123
```

### Creating Your Own Entity

See `examples/custom_entity_example.py` for a complete walkthrough. The key steps:

1. Subclass `composer.Entity`
2. Implement `_build()` to create or load an MJCF model
3. Implement `mjcf_model` property to return the root element
4. Optionally define an `Observables` inner class with `@define.observable` methods

### Adding Domain Randomization

See `examples/domain_randomization_example.py`. The pattern:

1. Create an `MJCFVariator`
2. Bind MJCF elements and attributes to `distributions.Uniform`, `Normal`, etc.
3. Call `variator.apply_variations(random_state)` during `initialize_episode_mjcf`

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout, follows PEP 8, and uses Google-style docstrings with `Args`, `Returns`, and `Example` sections.

---

## References

- [dm_control GitHub repository](https://github.com/google-deepmind/dm_control)
- [Composer API documentation](https://github.com/google-deepmind/dm_control/tree/main/dm_control/composer)
- [dm_env interface specification](https://github.com/google-deepmind/dm_env)
- [MuJoCo documentation](https://mujoco.readthedocs.io/)

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with the dm_control source repository.
