"""Tests for the Composer environment building workflow."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import composer

from src.arenas.empty_arena import EmptyArena
from src.entities.ball_entity import BallEntity
from src.entities.target_entity import TargetEntity
from src.tasks.reach_task import ReachTask
from src.utils.env_helpers import inspect_environment, make_environment, run_episode


class TestBallEntity:
    def test_build(self):
        ball = BallEntity(radius=0.05)
        assert ball.mjcf_model is not None
        assert ball.body is not None

    def test_observables(self):
        ball = BallEntity()
        ball.observables.position.enabled = True
        ball.observables.velocity.enabled = True
        obs_dict = ball.observables.as_dict()
        assert "position" in obs_dict
        assert "velocity" in obs_dict


class TestTargetEntity:
    def test_build(self):
        target = TargetEntity(radius=0.1)
        assert target.mjcf_model is not None
        assert target.body is not None
        assert target.site is not None


class TestEmptyArena:
    def test_build(self):
        arena = EmptyArena(ground_size=(4.0, 4.0))
        assert arena.mjcf_model is not None
        assert arena.ground is not None


class TestReachTask:
    def test_root_entity(self):
        task = ReachTask()
        assert task.root_entity is not None

    def test_task_creates_environment(self):
        task = ReachTask()
        env = composer.Environment(task=task, time_limit=2.0, random_state=0)
        timestep = env.reset()
        assert timestep.first()


class TestMakeEnvironment:
    def test_default(self):
        env = make_environment(random_state=0)
        assert env.action_spec() is not None
        assert env.observation_spec() is not None

    def test_reset_and_step(self):
        env = make_environment(random_state=0, time_limit=2.0)
        timestep = env.reset()
        assert timestep.first()
        action = np.zeros(env.action_spec().shape)
        timestep = env.step(action)
        assert not timestep.first()


class TestInspectEnvironment:
    def test_keys(self):
        env = make_environment(random_state=0)
        specs = inspect_environment(env)
        assert "action_spec" in specs
        assert "observation_spec" in specs


class TestRunEpisode:
    def test_random_policy(self):
        env = make_environment(random_state=0, time_limit=1.0)
        result = run_episode(env, max_steps=50)
        assert "total_reward" in result
        assert "num_steps" in result
        assert result["num_steps"] > 0
