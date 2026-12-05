"""Downstream training on a frozen exploration milestone (Step 5).

Phase 1 trains a fresh reward/end model on the selected task's recorded rewards. Phase 2
freezes it and trains a fresh PMPO policy in imagination on its predicted task reward. The
milestone's denoiser stays frozen throughout. Training runs in `.seed_<seed>.tmp/` next to
the reserved output `<run>/downstream/steps_N/<task>/seed_<seed>/` and is renamed to it when
complete. Checkpoints at completed updates allow a faithful resume; the real task is then
evaluated with a deterministic policy.
"""
from copy import deepcopy
import hashlib
import json
import math
from datetime import datetime, timezone
import os
from pathlib import Path
import secrets
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from dm_control import suite
from hydra.utils import instantiate
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict
import torch
from torch.utils.data import DataLoader
import wandb

from agent import Agent
from coroutines.frame_history import FrameHistory
from data import BatchSampler, collate_segments_without_rewards
from data.milestone import (RETURN_CONVENTION, SUMMARY_FILE, check_evaluation_config, deterministic_policy_description,
                            downstream_output_dir, downstream_summary, evaluation_path, exploration_identity, load_milestone,
                            method_label, milestone_members, protocol_id, read_json, shared_run_path, state_sha256,
                            write_json)
from data.utils import make_task_reward_collate
from utils import physical_gpu_index
from envs import DMControlEnv, TIME_LIMIT_ONLY_DOMAINS, WorldModelEnv, make_dm_control_env
from envs.remote_env import EnvProcess, EnvProcessLost
from models.pmpo_beta import (PMPOBeta, PMPOOptimizers, check_controller_state, controller_settings, metric_path,
                              reward_statistics)
from utils import (Progress, check_same_packages, configure_opt, get_lr_sched, rng_state, save_atomically, say,
                   set_rng_state, set_seed, source_identity)

# Bumped when the checkpoint contents needed for faithful resume change. 2: milestone
# replay content checksum; 3: committed metrics-log byte boundary and prefix checksum.
DOWNSTREAM_RESUME_FORMAT = 3
# Settings a resume may change: how it is launched, where the (moved) milestone is, and logging
# (W&B mode/names and the diagnostics-only debug flags; they change no loss, update or RNG draw).
RESUME_MAY_CHANGE = ("downstream.mode", "initialization.milestone_path", "wandb", "rew_end_model.debug_metrics",
                     "agent.actor_critic.debug_metrics", "evaluation.during_training")

# W&B (wandb.mode: disabled | offline | online). One run per exploration run x task x adaptation seed x denoiser
# member, shared by every milestone adapted for them (shared_run_path: its identity and publication state as
# JSON). Each milestone's process attaches to it in turn; the folder launcher only prepares the record. Every
# adaptation stays independent (fresh models, own outputs and metrics.jsonl); in the shared history each
# milestone has its own block of W&B steps (register_milestone): one row per update (reward model, then PMPO),
# then its after-training evaluation. The W&B step of an update is its block's first step plus its index in
# that training, so a resume knows which rows the checkpoint committed. Every update row is derived from its
# metrics.jsonl row (wandb_row), which is therefore also the history a resume backfills from. Update rows of one
# process reach the server in order, so for an update a step below the server's next step is on the server.
# Evaluation points are confirmed only by the server's history (reconcile_evaluations), never by a local logged
# state or by later server rows.
REWARD_AXIS = "reward_model/train/core/num_updates"  # this adaptation's own counters (restart at every milestone)
POLICY_AXIS = "actor_critic/train/core/num_batch_train_actor_critic"
# Training charts: updates counted across the run's milestones (each milestone trains fresh models).
REWARD_CUMULATIVE_AXIS = "reward_model/train/core/cumulative_updates"
POLICY_CUMULATIVE_AXIS = "actor_critic/train/core/cumulative_updates"
EVAL_AXIS = "exploration/train_env_steps"  # the milestone's recorded collected_steps; also identifies training rows
# Evaluation points: the run's primary protocol (seeds, step limit; recorded in the shared run's record) under
# eval/, any other protocol under eval_protocols/protocol-<id>/, so incompatible protocols never share a curve.
PRIMARY_EVAL = "eval"
OTHER_EVAL = "eval_protocols"
# Per-seed returns of those evaluations: seed_returns/<namespace>/seed_<s>/return, logged but hidden from the
# automatic charts (only the aggregates are drawn).
SEED_RETURNS = "seed_returns"
# Monitoring during policy training (evaluation.during_training, DIAMOND-style): train_eval/return_<stat> on the
# policy-update axis, per-seed returns hidden under train_eval_seed_returns/seed_<s>/return. Carried in the
# metrics.jsonl row of the policy update after which they were taken, so a resume backfills them like the update.
TRAIN_EVAL = "train_eval"
TRAIN_EVAL_SEEDS = "train_eval_seed_returns"
RETURN_STATS = ("max", "median", "mean", "min", "std")
SHARED_RUN_SCHEMA = 1
HISTORY_ATTEMPTS = 3
HISTORY_RETRY_SECONDS = 0.2
_publication_run, _publication_next = None, 0
# Reward-model keys below reward_model/train/: W&B name -> metrics.jsonl name. Debug keys only with
# rew_end_model.debug_metrics (rows that recorded prediction_mae).
REWARD_CORE = dict(loss_reward="loss_rew", predicted_reward_mean="predicted_reward_mean",
                   target_reward_mean="target_reward_mean")
REWARD_DEBUG = dict(loss_total="loss_total", loss_end="loss_end", grad_norm="grad_norm_before_clip",
                    prediction_mae="prediction_mae")
# Actor objectives of the downstream controller: sign (default) or advantage_weighted (as the exploration presets).
DOWNSTREAM_OBJECTIVES = ("sign", "advantage_weighted")
# Where the controller learns (downstream.policy_env): imagination, or the real task (diagnostic).
POLICY_ENVS = ("imagination", "real")
# Controller metrics not published with the sign objective: advantage-weight statistics (always 0 or 1 there).
# advantage_weighted publishes them (weights/clipped_fraction_<group>; the weight_* debug keys with debug metrics).
UNPUBLISHED_POLICY_PREFIXES = ("weight_clipped_fraction_", "weight_mean_", "weight_max_", "weight_std_")
NOT_RECORDED = "not recorded"


class DownstreamTrainer:
    def __init__(self, cfg: DictConfig, resume: bool = False) -> None:
        for name in ("rew_end_model", "actor_critic"):
            steps = cfg[name].training.steps
            if not isinstance(steps, int) or steps < 1:
                raise ValueError(f"{name}.training.steps must be a positive integer, got {steps!r}")
        every = cfg.checkpointing.every
        if every is not None and (not isinstance(every, int) or every < 1):
            raise ValueError(f"checkpointing.every must be null or a positive integer, got {every!r}")
        check_evaluation_config(cfg.evaluation)
        check_training_evaluation(OmegaConf.select(cfg, "evaluation.during_training"))
        check_control_tuning(cfg)
        if cfg.agent.actor_critic.actor_objective not in DOWNSTREAM_OBJECTIVES:
            raise ValueError(f"Downstream PMPO supports agent.actor_critic.actor_objective in {DOWNSTREAM_OBJECTIVES}, "
                             f"got {cfg.agent.actor_critic.actor_objective!r}")
        self.reward_divisor = check_reward_divisor(OmegaConf.select(cfg, "actor_critic.training.reward_divisor",
                                                                    default=1.0))
        # downstream.policy_env: imagination (default; the world model and the learned reward) or real (diagnostic:
        # the same controller trained in the real task with its true reward; no reward model; not resumable).
        self.policy_env = OmegaConf.select(cfg, "downstream.policy_env", default="imagination")
        if self.policy_env not in POLICY_ENVS:
            raise ValueError(f"downstream.policy_env must be one of {POLICY_ENVS}, got {self.policy_env!r}")
        if self.policy_env == "real" and resume:
            raise ValueError("downstream.policy_env=real cannot be resumed (the real environments' state is not "
                             "checkpointed); delete the work folder and rerun")
        task_name, seed = cfg.downstream.task_name, cfg.downstream.seed
        set_seed(seed)  # downstream randomness comes only from its own seed
        torch.backends.cudnn.deterministic = True
        use_cuda = cfg.common.devices != "cpu" and torch.cuda.is_available()
        self._device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")  # reported by downstream_main

        # The exact milestone: validated denoiser, replay versions and task labels.
        # Ensemble milestones: one configured member (default 0) is the frozen denoiser.
        member_index = OmegaConf.select(cfg, "initialization.member_index", default=0)
        self.milestone = load_milestone(cfg.initialization.milestone_path, task_name, map_location=self._device,
                                        cache_in_ram=True, member_index=member_index)
        manifest = self.milestone.manifest
        self.member_sha256 = state_sha256(self.milestone.denoiser_state)
        if manifest["domain"] not in TIME_LIMIT_ONLY_DOMAINS:
            raise ValueError(f"Domain {manifest['domain']!r} is not verified to end only at its time limit")
        if self.milestone.dataset.counts_end[1] > 0:
            raise ValueError("Milestone replay has true terminations; downstream supports time-limit-only tasks")

        # The milestone's own env and denoiser configuration define the models.
        cfg = deepcopy(cfg)
        with open_dict(cfg):
            for key in ("milestones_dir", "milestone_steps"):  # launcher-level (downstream_main)
                if cfg.initialization.pop(key, None) is not None:
                    raise ValueError(f"A downstream trainer takes one milestone; initialization.{key} is for downstream_main.py")
            cfg.env.train = manifest["model"]["env"]
            cfg.agent.denoiser = manifest["model"]["denoiser"]
        # Noisy-TV milestones (envs/cartpole_noisy_tv.py): downstream adaptation is outside the noisy-TV test and its
        # evaluation builds a plain DMControlEnv, so an enabled TV would be silently dropped. Clean (enabled false)
        # emits the original rendering and adapts as usual.
        tv = (manifest["model"]["env"] or {}).get("noisy_tv")
        if tv is not None and tv.get("enabled"):
            raise ValueError(f"Milestone {self.milestone.path} was explored with an enabled noisy TV; downstream "
                             "adaptation for noisy-TV conditions is not specified (AlEATRORISTIC_EXPERIMENT_DESIGN.md)")
        OmegaConf.resolve(cfg)
        self.cfg = cfg

        # Outputs: never overwrite; trained in a work folder renamed when complete.
        self.output_dir = downstream_output_dir(self.milestone.path, task_name, seed, self.milestone.member_index)
        self._work_dir = self.output_dir.with_name(f".{self.output_dir.name}.tmp")
        self._path_checkpoint = self._work_dir / "checkpoints" / "state.pt"
        if self.output_dir.exists():
            raise FileExistsError(f"Downstream output {self.output_dir} already exists; not overwriting it")
        if resume:
            if not self._path_checkpoint.is_file():
                raise FileNotFoundError(f"No resumable downstream checkpoint at {self._path_checkpoint}")
        else:
            if self._work_dir.exists():
                raise FileExistsError(f"Incomplete downstream output {self._work_dir} from an earlier attempt; "
                                      f"resume it with downstream.mode=resume or delete it to rerun")
            self._work_dir.mkdir(parents=True)
            OmegaConf.save(cfg, self._work_dir / "config.yaml")

        # Models: frozen milestone denoiser, fresh reward/end model and PMPO.
        spec = action_spec(manifest["domain"], task_name)
        self.agent = Agent(instantiate(cfg.agent, **spec))
        self.agent.to(self._device)
        self.agent.denoiser.load_state_dict(self.milestone.denoiser_state)
        self.agent.denoiser.requires_grad_(False).eval()
        # actor_critic.training.actor_init: null (a fresh controller) or an exploration checkpoint whose actor starts
        # the task policy (the critic stays fresh). A resume restores everything from its own checkpoint instead.
        self.actor_init = None
        init_path = OmegaConf.select(cfg, "actor_critic.training.actor_init", default=None)
        if init_path is not None and not resume:
            self.actor_init = load_exploration_actor(
                self.agent.actor_critic, Path(init_path), self.member_sha256,
                other_run=bool(OmegaConf.select(cfg, "actor_critic.training.actor_init_other_run", default=False)))
        self.agent.rew_end_model.debug_metrics = bool(OmegaConf.select(cfg, "rew_end_model.debug_metrics", default=False))
        self.rew_end_opt = configure_opt(self.agent.rew_end_model, **cfg.rew_end_model.optimizer)
        self.rew_end_lr_sched = get_lr_sched(self.rew_end_opt, cfg.rew_end_model.training.lr_warmup_steps)
        self.actor_critic_opt = PMPOOptimizers(self.agent.actor_critic, cfg.actor_critic.training.lr_warmup_steps)

        # Replay sampling over the milestone's fixed dataset (see BatchSampler): reward-model
        # windows may pad on both sides; imagination prompts pad only before an episode start.
        dataset = self.milestone.dataset
        c = cfg.rew_end_model.training
        sampler = BatchSampler(dataset, 0, 1, c.batch_size, c.seq_length, c.sample_weights, can_sample_beyond_end=True)
        collate = make_task_reward_collate(self.milestone.task_index, self.milestone.successor_observations)
        # Creating the iterator draws one global Torch number; a resume restores RNG afterwards.
        self._reward_batches = iter(DataLoader(dataset, batch_sampler=sampler, collate_fn=collate))
        c = cfg.actor_critic.training
        sampler = BatchSampler(dataset, 0, 1, c.batch_size, cfg.agent.denoiser.inner_model.num_steps_conditioning,
                               c.sample_weights)
        prompts = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_segments_without_rewards)
        # Predicted task reward; no end sampling: imagined episodes end by horizon truncation.
        # PMPO draws a fresh prompt iterator from its own RNG stream for every update.
        self.rl_env = WorldModelEnv(self.agent.denoiser, self.agent.rew_end_model, prompts,
                                    instantiate(cfg.world_model_env), sample_ends=False)
        self._real_env = None
        if self.policy_env == "real":
            # actor_critic.training.batch_size real environments, each continued for imagination_horizon steps per
            # update: the same batch shape as imagination. Reward: the environment's true task reward.
            env = cfg.env.train
            self._real_env = make_dm_control_env(c.batch_size, self._device, env.domain_name, [task_name], env.size,
                                                 env.camera_id, env.action_repeat, env.time_limit)
            self.agent.actor_critic.setup_real_training(self._real_env)
        else:
            self.agent.actor_critic.setup_training(self.rl_env)
        # actor_critic.training.reward_divisor: PMPO's returns use predicted task reward / divisor (the critic's
        # targets and values shrink with it; both actor objectives ignore the scale). 1: no hook, as before
        # (the real environment always gives its reward through the hook).
        self._reward_scale = None
        if self.reward_divisor != 1.0 or self.policy_env == "real":
            self._reward_scale = TaskRewardScale(self.reward_divisor)
            self.agent.actor_critic.set_intrinsic_reward_fn(self._reward_scale)

        # then "actor_critic", then "done"; the real environment needs no reward model (it stays untrained)
        self.phase = "actor_critic" if self.policy_env == "real" else "rew_end_model"
        self.num_updates = dict(rew_end_model=0, actor_critic=0)
        self.source = source_identity(Path(__file__).resolve().parents[1])
        self._wandb_next = 0  # the next W&B step to log (rows below it are on the W&B server)
        self._replayed = None  # resume: updates the server already holds from the interrupted segment
        self._resume_event = {}  # resume: what the W&B reconciliation found (summary "resume")
        # The shared run (dict(path, record)) and this milestone's block of W&B steps in it; a work folder from
        # before shared runs resumes its own run with the block at step 0 (no record).
        self._shared, self._block = None, None
        self._blocked = False  # the run holds later steps than this block: its remaining rows cannot be logged
        rng = None
        if resume:
            rng = self.load_checkpoint()
            self.log_row(dict(phase="resume", resumed_phase=self.phase, num_updates=dict(self.num_updates)))
        state = rng_state()
        self.start_wandb(resume)  # W&B draws no training random numbers: the state is put back
        set_rng_state(rng if resume else state)  # last: everything above may consume random numbers

    # ------------------------------------------------------------------ training

    def run(self) -> Path:
        try:
            output_dir = self._run()
        except BaseException as error:  # the W&B run is marked failed (a killed process stays "running")
            finish_wandb("failed", error)
            raise
        finish_wandb("completed")
        if self._shared is not None:  # finished (uploaded): confirm what the server holds; nothing is logged
            reconcile_evaluations(self._shared, 0, self.cfg.wandb.mode == "offline", recover=False)
        return output_dir

    def _run(self) -> Path:
        # Phases completed before a resume are skipped (no bar).
        if self.phase == "rew_end_model":
            self.train_reward_model()
        if self.phase == "actor_critic":
            try:
                self.train_policy()
            finally:
                if self._real_env is not None:
                    self._real_env.close()
        output_dir = self.save()
        if wandb.run is not None:
            wandb.summary["output"] = str(output_dir.resolve())
            if self._shared is not None:
                wandb.summary[f"milestones/{self.milestone.path.name}"] = summary_value(dict(
                    self.milestone_summary(), status="trained", output=str(output_dir.resolve())))
        try:
            if self.cfg.evaluation.after_training:
                if self._shared is not None:
                    target = evaluation_path(output_dir, self.milestone.task_name, self.cfg.evaluation.seeds,
                                             self.cfg.evaluation.max_steps, self.agent.actor_critic.state_dict())
                    prepare_evaluation(self._shared, target,
                                       dict(seeds=list(self.cfg.evaluation.seeds), max_steps=self.cfg.evaluation.max_steps),
                                       "after_training", self._block["evaluation_step"])
                result = evaluate_policy(self.agent.actor_critic, self.cfg.env.train, self.milestone.task_name,
                                         self.cfg.evaluation.seeds, self.cfg.evaluation.max_steps)
                path = save_evaluation(output_dir, result, self.agent.actor_critic.state_dict(), "after_training")
                report_evaluation(result, path)
                steps = self.milestone.manifest["collected_steps"]
                if self._shared is not None:  # its reserved step, unless the run already holds later steps
                    publish_evaluation(self._shared, path, result, steps, "after_training",
                                       None if self._blocked else self._block["evaluation_step"])
                else:
                    log_evaluation(result, path, steps, "after_training", self.total_updates(), self._wandb_next)
        finally:  # also when the evaluation fails: the published outputs stay
            say(f"Downstream outputs saved: > {output_dir.resolve()}")
        return output_dir

    def train_reward_model(self) -> None:
        steps = self.cfg.rew_end_model.training.steps
        self.agent.rew_end_model.train()
        pbar = Progress(total=steps, initial=self.num_updates["rew_end_model"], desc="Reward-predictor training",
                        unit="updates")
        while self.num_updates["rew_end_model"] < steps:
            self.reward_model_update()
            pbar.update(1)
            self.maybe_checkpoint("rew_end_model", steps)
        pbar.close()
        # Frozen from here: PMPO only reads its predictions.
        self.agent.rew_end_model.requires_grad_(False).eval()
        self.phase = "actor_critic"
        self.save_checkpoint()

    def train_policy(self) -> None:
        steps = self.cfg.actor_critic.training.steps
        self.agent.actor_critic.train()
        pbar = Progress(total=steps, initial=self.num_updates["actor_critic"], desc="Task-policy training", unit="updates")
        while self.num_updates["actor_critic"] < steps:
            self.policy_update()
            pbar.update(1)
            self.maybe_checkpoint("actor_critic", steps)
        pbar.close()
        self.phase = "done"
        self.save_checkpoint()

    def reward_model_update(self) -> None:
        model, c = self.agent.rew_end_model, self.cfg.rew_end_model.training
        batch = next(self._reward_batches).to(self._device)
        self.rew_end_opt.zero_grad()
        loss, metrics = model(batch)
        loss.backward()
        metrics.pop("confusion_matrix")
        metrics["grad_norm_before_clip"] = torch.nn.utils.clip_grad_norm_(model.parameters(), c.max_grad_norm)
        self.rew_end_opt.step()
        metrics["lr"] = self.rew_end_lr_sched.get_last_lr()[0]
        self.rew_end_lr_sched.step()
        self.num_updates["rew_end_model"] += 1
        self.log("rew_end_model", metrics)

    def policy_update(self) -> None:
        self.actor_critic_opt.zero_grad()
        loss, metrics = self.agent.actor_critic()
        loss.backward()
        metrics.update(self.actor_critic_opt.step())
        # The predicted task rewards this update gave the lambda returns (no second reward-model pass), in task
        # units (before reward_divisor).
        rewards = self.agent.actor_critic.last_reward if self._reward_scale is None else self._reward_scale.last_raw
        metrics.update(reward_statistics(rewards, "task_reward", self.agent.actor_critic.debug_metrics))
        self.num_updates["actor_critic"] += 1
        metrics.update(self.training_evaluation())
        self.log("actor_critic", metrics)

    def training_evaluation(self) -> Dict[str, float]:
        """The monitoring evaluation due after this policy update (evaluation.during_training: every N updates,
        one deterministic episode per seed), as train_eval/ metrics of the update's row; none when not due or off.
        evaluate_policy restores the global RNG states and the model's modes: training is unchanged."""
        c = OmegaConf.select(self.cfg, "evaluation.during_training")
        if c is None or c.every is None or self.num_updates["actor_critic"] % c.every:
            return {}
        result = evaluate_policy(self.agent.actor_critic, self.cfg.env.train, self.milestone.task_name,
                                 list(c.seeds), c.max_steps)
        return training_evaluation_row(result)

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate the current policy in the real task without changing training state."""
        return evaluate_policy(self.agent.actor_critic, self.cfg.env.train, self.milestone.task_name,
                               self.cfg.evaluation.seeds, self.cfg.evaluation.max_steps)

    # ------------------------------------------------------------------ logging and outputs

    def log(self, phase: str, metrics: Dict[str, Any]) -> None:
        # (phase, update) identifies a row; updates replayed after a resume repeat it.
        row = dict(phase=phase, update=self.num_updates[phase], **{k: float(v) for k, v in metrics.items()})
        self.log_row(row)  # first: the local record a later resume can backfill W&B from
        self.publish(row)

    def log_row(self, row: Dict[str, Any]) -> None:
        with open(self._work_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # ------------------------------------------------------------------ W&B

    def total_updates(self) -> int:
        return self.cfg.rew_end_model.training.steps + self.cfg.actor_critic.training.steps

    def wandb_step(self, phase: str, update: int) -> int:
        """The W&B step of an update: its block's first step plus its index in this training, reward-model
        updates first."""
        first = self._block["first_step"] if self._block else 0
        return first + update - 1 + (self.cfg.rew_end_model.training.steps if phase == "actor_critic" else 0)

    def publish(self, row: Dict[str, Any]) -> None:
        if wandb.run is None or self._blocked:
            return
        step = self.wandb_step(row["phase"], row["update"])
        if step < self._wandb_next:  # replayed after a resume; the server holds this update already
            self.check_replayed(step, row)
            return
        if step < server_next_step():
            self._blocked = True
            say("W&B warning: later publications closed this milestone's block; remaining updates stay in metrics.jsonl only")
            return
        log_wandb(wandb_row(row, self.cfg.agent.actor_critic.actor_distribution, self._block,
                            self.cfg.agent.actor_critic.actor_objective), step)
        self._wandb_next = step + 1

    def check_replayed(self, step: int, row: Dict[str, Any]) -> None:
        """A replayed update is not logged again; its values are compared with the local record of
        the interrupted segment (what was sent to the server)."""
        earlier = (self._replayed or {}).pop(step, None)
        outcome = "unverified" if earlier is None else "matched" if earlier == row else "mismatched"
        key = f"replayed_{outcome}"
        self._resume_event[key] = self._resume_event.get(key, 0) + 1
        wandb.summary["resume"] = summary_value(self._resume_event)  # kept here: the summary holds it as JSON text
        if outcome == "mismatched":
            say(f"W&B warning: replayed {row['phase']} update {row['update']} (W&B step {step}) differs from the "
                f"value the interrupted segment sent; the server keeps the earlier value")

    def start_wandb(self, resume: bool) -> None:
        """Attach to the run shared by this exploration run, task, adaptation seed and member (its record,
        shared_run_path, is created if absent), reconcile the recorded evaluations with the server's history
        (reconcile_evaluations: missing ones are logged again), and take this milestone's block of steps (a
        resume keeps its block). The work folder's
        wandb_run.json (published with the output) names the run and its record. A work folder from before
        shared runs resumes its own run. Nothing with wandb.mode=disabled."""
        mode = OmegaConf.select(self.cfg, "wandb.mode", default="disabled")
        if mode == "disabled":
            return
        m = self.milestone
        path_identity = self._work_dir / "wandb_run.json"
        identity = json.loads(path_identity.read_text()) if resume and path_identity.is_file() else None
        config = dict(OmegaConf.to_container(self.cfg), provenance=self.provenance())
        if identity is not None and "shared_run" not in identity:  # its own run, from before shared runs
            name, group = run_names(self.cfg, m.path, m.member_index, milestone_members(m.manifest), m.manifest)
            init_wandb(self.cfg, identity, name, group, "adaptation", self._device, config=config)
            path_identity.write_text(json.dumps(run_identity(), indent=2))
            define_axes()
            self.reconcile_wandb(identity)
            begin_status("adaptation")
            return
        path = shared_run_path(m.path, m.task_name, self.cfg.downstream.seed, m.member_index)
        name, group = run_names(self.cfg, m.path, m.member_index, milestone_members(m.manifest), m.manifest)
        record = open_shared_run(self.cfg, path, name, group)
        registered = m.path.name in record["milestones"]
        config["initialization"].pop("milestone_path", None)  # per milestone: in the summary (milestones/<name>)
        config["provenance"] = {k: v for k, v in config["provenance"].items() if k not in ("milestone", "denoiser_member")}
        init_wandb(self.cfg, record["identity"], name, group, "adaptation", self._device, config=config)
        self._shared = dict(path=path, record=record)
        save_shared_identity(self._shared)
        define_axes()
        server = server_next_step()
        reconcile_evaluations(self._shared, server, wandb_offline(self.cfg))
        self._block = register_milestone(self._shared, m, self.cfg.rew_end_model.training.steps,
                                         self.cfg.actor_critic.training.steps, fresh=not (resume and registered),
                                         server=server)
        path_identity.write_text(json.dumps(dict(run_identity(), shared_run=Path(
            os.path.relpath(path, self._work_dir)).as_posix()), indent=2))
        wandb.summary[f"milestones/{m.path.name}"] = summary_value(dict(self.milestone_summary(), status="training"))
        if resume:
            self.reconcile_wandb(identity if registered else None)
        else:
            self._wandb_next = self._block["first_step"]  # a new block starts at or after the server's next step
        begin_status("adaptation")

    def milestone_summary(self) -> Dict[str, Any]:
        """This milestone in the shared run's summary: what it is and where its rows and evaluation are."""
        m, b = self.milestone, self._block
        return dict(train_env_steps=m.manifest["collected_steps"], identity=m.manifest["identity"],
                    path=str(m.path.resolve()), member_index=m.member_index, member_sha256=self.member_sha256,
                    attempt=b["attempt"], first_step=b["first_step"], evaluation_step=b["evaluation_step"],
                    reward_offset=b["reward_offset"], policy_offset=b["policy_offset"])

    def reconcile_wandb(self, identity: Optional[Dict[str, Any]]) -> None:
        """On resume. The checkpoint committed one W&B row per completed update. Committed rows the
        server lacks (lost with a crash) are backfilled from metrics.jsonl; updates the server holds
        beyond the checkpoint (logged before the crash, now replayed) are not logged twice. An offline
        segment of an existing run cannot know the server's rows: nothing is backfilled. When the shared run
        already holds steps after this milestone's block (logged by another process since the crash), its
        remaining rows cannot be logged (W&B steps only increase); they stay in metrics.jsonl."""
        first = self._block["first_step"] if self._block else 0
        end = first + self.total_updates()
        committed_rows = sum(self.num_updates.values())
        committed = first + committed_rows
        rows = metrics_rows(self._work_dir / "metrics.jsonl")
        event = dict(count=sum(1 for r in rows if r.get("phase") == "resume"), from_phase=self.phase,
                     from_updates=dict(self.num_updates), committed_rows=committed_rows,
                     previous_status=(wandb.summary.get("status") or NOT_RECORDED) if identity else "no earlier W&B run",
                     mode=self.cfg.wandb.mode)
        if self._block is not None:
            event["block_first_step"] = first
        offline = bool(getattr(wandb.run, "offline", False))
        server = server_next_step()
        by_step = {}
        for r in rows:  # the last record of each update (a replayed update repeats an earlier one)
            if r.get("phase") in ("rew_end_model", "actor_critic"):
                by_step[self.wandb_step(r["phase"], r["update"])] = r
        if offline and identity is not None:
            event["note"] = "offline segment: the server's rows are unknown; nothing backfilled"
            self._wandb_next = committed
        elif server > end and server > committed:  # later rows of the run: none of this block can follow them
            event["server_rows"] = server
            event["note"] = "the shared run holds later steps; this milestone's remaining updates are not logged"
            self._blocked = True
            say("W&B warning: the shared run already holds later steps; this milestone's remaining updates stay in "
                "metrics.jsonl only")
        else:
            event["server_rows"] = server - first if self._block is not None else server
            start = max(server, first)
            if start < committed:
                missing = [s for s in range(start, committed) if s not in by_step]
                if missing:
                    raise RuntimeError(f"metrics.jsonl lacks committed updates (W&B steps {missing[:5]}...); cannot backfill")
                for step in range(start, committed):
                    log_wandb(wandb_row(by_step[step], self.cfg.agent.actor_critic.actor_distribution, self._block,
                                        self.cfg.agent.actor_critic.actor_objective), step)
                event["backfilled_rows"] = committed - start
                say(f"W&B: backfilled {committed - start} committed updates the server did not receive")
            elif server > committed:
                event["server_rows_beyond_checkpoint"] = server - committed
                self._replayed = {s: by_step.get(s) for s in range(committed, server)}
                say(f"W&B: {server - committed} updates after the checkpoint are on the server; "
                    "they are replayed without being logged again")
            self._wandb_next = max(server, committed)
        self._resume_event = event
        wandb.summary["resume"] = summary_value(event)

    def provenance(self) -> Dict[str, Any]:
        """What this adaptation run is (W&B config). Missing historical metadata is labelled, never guessed."""
        m, cfg, ac = self.milestone.manifest, self.cfg, self.agent.actor_critic
        exploration = m.get("exploration") or {}
        return dict(
            domain=m["domain"], task=self.milestone.task_name, adaptation_seed=cfg.downstream.seed,
            exploration=dict(method=exploration.get("method", NOT_RECORDED),
                             collection_mode=exploration.get("collection_mode", NOT_RECORDED),
                             intrinsic_reward_enabled=exploration.get("intrinsic_reward_enabled", NOT_RECORDED),
                             seed=exploration_seed(self.milestone.path, m),
                             run_folder=self.milestone.path.parent.parent.name),
            milestone=dict(name=self.milestone.path.name, path=str(self.milestone.path.resolve()),
                           collected_steps=m["collected_steps"], epoch=m.get("epoch"), identity=m["identity"],
                           replay_sha256=m["files"]["dataset"]["sha256"]),
            denoiser_member=dict(index=self.milestone.member_index, members=milestone_members(m), sha256=self.member_sha256),
            controller=dict(controller_settings(ac.cfg), actor_objective=ac.objective_settings(),
                            debug_metrics=bool(ac.debug_metrics)),
            reward_model=dict(debug_metrics=bool(self.agent.rew_end_model.debug_metrics)),
            reward_divisor=self.reward_divisor,
            actor_init=self.actor_init or OmegaConf.select(cfg, "actor_critic.training.actor_init", default=None),
            budgets=dict(rew_end_model=OmegaConf.to_container(cfg.rew_end_model.training),
                         actor_critic=OmegaConf.to_container(cfg.actor_critic.training)),
            evaluation=evaluation_protocol(cfg.evaluation), source=self.source)

    def save(self) -> Path:
        torch.save(self.agent.rew_end_model.state_dict(), self._work_dir / "rew_end_model.pt")
        torch.save(self.agent.actor_critic.state_dict(), self._work_dir / "actor_critic.pt")
        manifest = self.milestone.manifest
        summary = dict(
            milestone=dict(path=Path(os.path.relpath(self.milestone.path, self.output_dir)).as_posix(),
                           identity=manifest["identity"], collected_steps=manifest["collected_steps"],
                           member_index=self.milestone.member_index,
                           member_sha256=state_sha256(self.milestone.denoiser_state)),
            task_name=self.milestone.task_name,
            task_index=self.milestone.task_index,
            seed=self.cfg.downstream.seed,
            num_updates=self.num_updates,
            files=dict(config="config.yaml", metrics="metrics.jsonl", rew_end_model="rew_end_model.pt",
                       actor_critic="actor_critic.pt"),
            note="Completed training: final weights. Evaluations are in evaluations/.",
        )
        write_json(self._work_dir / SUMMARY_FILE, summary)
        os.replace(self._work_dir, self.output_dir)
        shutil.rmtree(self.output_dir / "checkpoints", ignore_errors=True)  # training is complete
        return self.output_dir

    # ------------------------------------------------------------------ checkpoints

    def maybe_checkpoint(self, phase: str, steps: int) -> None:
        every, done = self.cfg.checkpointing.every, self.num_updates[phase]
        if every is not None and done % every == 0 and done < steps:  # phase ends save anyway
            self.save_checkpoint()

    def save_checkpoint(self) -> None:
        """Atomic: an interrupted write leaves the previous checkpoint usable."""
        with open(self._work_dir / "metrics.jsonl", "a+b") as metrics:
            metrics.flush()
            os.fsync(metrics.fileno())
            metrics_bytes = metrics.tell()
            metrics.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: metrics.read(1 << 20), b""):
                digest.update(chunk)
        state = dict(
            format=DOWNSTREAM_RESUME_FORMAT,
            metrics_bytes=metrics_bytes,
            metrics_sha256=digest.hexdigest(),
            phase=self.phase,
            num_updates=dict(self.num_updates),
            rew_end_model=self.agent.rew_end_model.state_dict(),
            actor_critic=self.agent.actor_critic.state_dict(),  # incl. prior and PMPO's private RNG
            rew_end_opt=self.rew_end_opt.state_dict(),
            rew_end_lr_sched=self.rew_end_lr_sched.state_dict(),
            actor_critic_opt=self.actor_critic_opt.state_dict(),
            rng=rng_state(),
            config=OmegaConf.to_container(self.cfg),
            # The frozen denoiser and replay are referenced, not copied. dataset.pt's checksum
            # (verified by load_milestone) pins every episode file's contents.
            milestone=dict(path=Path(os.path.relpath(self.milestone.path, self._work_dir)).as_posix(),
                           identity=self.milestone.manifest["identity"],
                           dataset_sha256=self.milestone.manifest["files"]["dataset"]["sha256"]),
            source=self.source,
        )
        self._path_checkpoint.parent.mkdir(exist_ok=True)
        save_atomically(state, self._path_checkpoint)

    def load_checkpoint(self) -> Dict[str, Any]:
        # Trusted, locally written checkpoint (RNG states, numpy arrays): weights_only=False.
        state = torch.load(self._path_checkpoint, map_location=self._device, weights_only=False)
        if state.get("format") == 1:
            raise ValueError(f"{self._path_checkpoint} predates the replay content checksum (format 1); "
                             f"it cannot be resumed faithfully. Start a new run.")
        if state.get("format") == 2 or (state.get("format") == DOWNSTREAM_RESUME_FORMAT and
                                        not {"metrics_bytes", "metrics_sha256"} <= state.keys()):
            raise ValueError(f"{self._path_checkpoint} predates the committed metrics boundary; "
                             "its history cannot be verified. Resume with its own copied source or start a new run.")
        if state.get("format") != DOWNSTREAM_RESUME_FORMAT:
            raise ValueError(f"{self._path_checkpoint} is not a downstream training checkpoint")
        check_same_packages(state["source"])
        if state["milestone"]["identity"] != self.milestone.manifest["identity"]:
            raise ValueError("Checkpoint was trained on a different milestone")
        if state["milestone"]["dataset_sha256"] != self.milestone.manifest["files"]["dataset"]["sha256"]:
            raise ValueError("Checkpoint was trained on a different milestone replay (dataset.pt checksum differs)")
        if (self._work_dir / state["milestone"]["path"]).resolve() != self.milestone.path.resolve():
            raise ValueError("Checkpoint refers to a milestone at a different place in the run folder")
        changed = changed_settings(normalized_saved_config(state["config"]), OmegaConf.to_container(self.cfg))
        if changed:
            raise ValueError(f"Cannot resume with different settings: {changed}")
        check_controller_state(state["actor_critic"].get("_extra_state"), self.agent.actor_critic.cfg,
                               source=f"{self._path_checkpoint}'s controller")  # before any weights
        recover_metrics_log(self._work_dir / "metrics.jsonl", state["metrics_bytes"], state["metrics_sha256"])
        self.agent.rew_end_model.load_state_dict(state["rew_end_model"])
        self.agent.actor_critic.load_state_dict(state["actor_critic"])
        self.rew_end_opt.load_state_dict(state["rew_end_opt"])
        self.rew_end_lr_sched.load_state_dict(state["rew_end_lr_sched"])
        self.actor_critic_opt.load_state_dict(state["actor_critic_opt"])
        self.phase, self.num_updates, self.source = state["phase"], dict(state["num_updates"]), state["source"]
        if self.phase != "rew_end_model":  # trained and frozen before the checkpoint
            self.agent.rew_end_model.requires_grad_(False).eval()
        return state["rng"]


def wandb_row(row: Dict[str, Any], actor_distribution: str, block: Optional[Dict[str, Any]] = None,
              actor_objective: str = "sign") -> Dict[str, float]:
    """The W&B row of one metrics.jsonl update row: reward_model/train/{core,debug}/ or the accepted
    actor_critic/train/<group>/ paths (metric_path), with this adaptation's own update counter and the
    cumulative one of the shared run (the block's offset plus the update), and the milestone's training env
    steps identifying the milestone. Without a block (a run of its own), the offsets are 0."""
    reward_offset, policy_offset = (block["reward_offset"], block["policy_offset"]) if block else (0, 0)
    if row["phase"] == "rew_end_model":
        out = {f"reward_model/train/core/{k}": row[v] for k, v in REWARD_CORE.items() if v in row}
        if "prediction_mae" in row:  # recorded with rew_end_model.debug_metrics
            out.update({f"reward_model/train/debug/{k}": row[v] for k, v in REWARD_DEBUG.items() if v in row})
        out[REWARD_AXIS] = row["update"]
        out[REWARD_CUMULATIVE_AXIS] = reward_offset + row["update"]
    else:
        monitoring = (f"{TRAIN_EVAL}/", f"{TRAIN_EVAL_SEEDS}/")  # evaluation.during_training, published as is
        unpublished = UNPUBLISHED_POLICY_PREFIXES if actor_objective == "sign" else ()
        out = {f"actor_critic/train/{metric_path(k, actor_distribution)}": v for k, v in row.items()
               if k not in ("phase", "update") and not k.startswith(unpublished + monitoring)}
        out.update({k: v for k, v in row.items() if k.startswith(monitoring)})
        out[POLICY_AXIS] = row["update"]
        out[POLICY_CUMULATIVE_AXIS] = policy_offset + row["update"]
    if block:
        out[EVAL_AXIS] = block["collected_steps"]
    return out


def protocol_label(path: Path) -> str:
    """protocol-<id>: the evaluation protocol (seeds and step limit) of an evaluation file, from its name."""
    return "protocol-" + Path(path).stem.rsplit("_protocol-", 1)[1]


def evaluation_namespace(path: Path, primary: Optional[str]) -> str:
    """eval for the run's primary evaluation protocol (its id; None: none recorded yet), else
    eval_protocols/protocol-<id>: another protocol never joins the primary curves."""
    return PRIMARY_EVAL if primary is not None and protocol_label(path) == f"protocol-{primary}" else \
        f"{OTHER_EVAL}/{protocol_label(path)}"


def evaluation_row(result: Dict[str, Any], collected_steps: Optional[int], namespace: str) -> Dict[str, float]:
    """The saved aggregates <namespace>/return_<stat> and the per-seed returns
    seed_returns/<namespace>/seed_<s>/return (hidden charts), at the milestone's data budget
    (namespace: evaluation_namespace)."""
    row = {f"{SEED_RETURNS}/{namespace}/seed_{e['seed']}/return": e["episode_return"] for e in result["episodes"]}
    row.update({f"{namespace}/return_{k}": result[f"return_{k}"] for k in RETURN_STATS})
    if collected_steps is not None:
        row[EVAL_AXIS] = collected_steps
    return row


def training_evaluation_row(result: Dict[str, Any]) -> Dict[str, float]:
    """A monitoring evaluation during policy training: train_eval/return_<stat> and the per-seed returns
    train_eval_seed_returns/seed_<s>/return (hidden charts)."""
    row = {f"{TRAIN_EVAL_SEEDS}/seed_{e['seed']}/return": float(e["episode_return"]) for e in result["episodes"]}
    row.update({f"{TRAIN_EVAL}/return_{k}": float(result[f"return_{k}"]) for k in RETURN_STATS})
    return row


class TaskRewardScale:
    """The PMPO reward hook for actor_critic.training.reward_divisor: returns predicted task reward / divisor and
    keeps the unscaled rewards of the last update (logging, in task units)."""

    def __init__(self, divisor: float) -> None:
        self.divisor, self.last_raw = float(divisor), None

    def __call__(self, infos: Any, rew: torch.Tensor) -> torch.Tensor:
        self.last_raw = rew.detach()
        return rew / self.divisor


def load_exploration_actor(model: PMPOBeta, path: Path, member_sha256: str, other_run: bool = False) -> Dict[str, Any]:
    """actor_critic.training.actor_init: start the task policy from an exploration run's actor. path: the run's
    checkpoints/state.pt or checkpoints/agent_versions/agent_epoch_N.pt, which must hold the milestone's own frozen
    denoiser (same content hash: the policy the milestone's data was collected with at that point) and the same
    controller settings except the imagination horizon. Only the actor is taken; its prior and initial snapshots start equal to it (kl_prior and
    kl_initial measure movement away from it). The critic, slow critic, optimizers and update counter stay fresh: the
    exploration critic valued the intrinsic reward. other_run (actor_critic.training.actor_init_other_run): accept
    another run's actor (the actor x world-model swap); only the denoiser check is skipped, and the provenance records
    it. Returns the provenance record."""
    if not path.is_file():
        raise FileNotFoundError(f"actor_critic.training.actor_init: no exploration checkpoint at {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    agent = state["agent"] if isinstance(state, dict) and "agent" in state else state
    denoiser = {k[len("denoiser."):]: v for k, v in agent.items() if k.startswith("denoiser.")}
    denoiser_sha256 = state_sha256(denoiser) if denoiser else None
    own = denoiser_sha256 == member_sha256
    if not own and not other_run:
        raise ValueError(f"actor_critic.training.actor_init: {path} does not hold this milestone's denoiser (another run "
                         f"or epoch); its policy did not collect this milestone's data (set "
                         f"actor_critic.training.actor_init_other_run=true to use it deliberately)")
    extra = agent.get("actor_critic._extra_state") or {}
    # The imagination horizon is not compared: it sets the rollout length the actor is trained on, not what its
    # weights mean (the actor maps the same frame stack to the same action distribution at any horizon).
    saved = dict(extra.get("controller") or {})
    exploration_horizon = saved.pop("imagination_horizon", None)
    expected = {k: v for k, v in controller_settings(model.cfg).items() if k != "imagination_horizon"}
    if not extra.get("controller") or saved != expected:
        raise ValueError(f"actor_critic.training.actor_init: the exploration controller {extra.get('controller')} differs "
                         f"from the downstream controller {controller_settings(model.cfg)} (the horizon may differ)")
    actor = {k[len("actor_critic.actor."):]: v for k, v in agent.items() if k.startswith("actor_critic.actor.")}
    for module in (model.actor, model.prior_actor, model.initial_actor):
        module.load_state_dict(actor)
    updates = agent.get("actor_critic.updates")
    return dict(path=str(path.resolve()), actor_sha256=state_sha256(actor), epoch=state.get("epoch"),
                exploration_updates=None if updates is None else int(updates),
                exploration_horizon=exploration_horizon, other_run=not own, checkpoint_denoiser_sha256=denoiser_sha256)


def check_reward_divisor(value: Any) -> float:
    """actor_critic.training.reward_divisor: a positive finite number (1: the predicted reward as is)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"actor_critic.training.reward_divisor must be a positive finite number, got {value!r}")
    return float(value)


def check_control_tuning(cfg: DictConfig) -> None:
    """A control_tuning entry must be a loaded config/control_tuning/<name>.yaml record (a mapping with its name).
    Hydra turns +control_tuning=<name> into the plain string <name> when that group or file is not found (e.g. a
    checkout without the file), and the run would train with the default controller under a tuning label."""
    tuning = OmegaConf.select(cfg, "control_tuning")
    if tuning is None:
        return
    if not isinstance(tuning, DictConfig) or not isinstance(tuning.get("name"), str):
        raise ValueError(f"control_tuning={tuning!r} is not a loaded tuning configuration: select an existing "
                         "config/control_tuning/<name>.yaml with +control_tuning=<name> (the file may be missing in "
                         "this checkout)")


def check_training_evaluation(c: Any) -> None:
    """evaluation.during_training: absent or every null (off), or every a positive integer with distinct integer
    seeds and a positive step limit."""
    if c is None or c.every is None:
        return
    if isinstance(c.every, bool) or not isinstance(c.every, int) or c.every < 1:
        raise ValueError(f"evaluation.during_training.every must be null or a positive integer, got {c.every!r}")
    seeds = list(c.seeds)
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"evaluation.during_training.seeds must be a non-empty list of distinct integers, got {seeds}")
    if isinstance(c.max_steps, bool) or not isinstance(c.max_steps, int) or c.max_steps < 1:
        raise ValueError(f"evaluation.during_training.max_steps must be a positive integer, got {c.max_steps!r}")


def summary_value(value: Any) -> Any:
    """Bookkeeping in the W&B summary: dicts and lists as JSON text. W&B draws a chart (empty: no history) for every
    numeric field of a dict-valued summary entry; text is listed in the run overview without charts."""
    return json.dumps(value, sort_keys=True, default=str) if isinstance(value, (dict, list)) else value


def metrics_rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.is_file() else []


def run_names(cfg: DictConfig, milestone_path: Path, member: int, members: Optional[int],
              manifest: Optional[Dict[str, Any]] = None, domain: Optional[str] = None) -> Tuple[str, str]:
    """W&B name and group of the run shared by the milestones of one exploration run, task, adaptation seed and
    member: wandb.name and wandb.group exactly as given; else <method>-<domain>-exploration-seed<N>
    (exploration_label)-<task>-adaptation-seed<s>[-member<k>], and the group the name."""
    default = exploration_label(Path(milestone_path).parent.parent, manifest, domain) + \
        f"-{cfg.downstream.task_name}-adaptation-seed{cfg.downstream.seed}" + \
        (f"-member{member}" if member or (members or 1) > 1 else "")
    name = OmegaConf.select(cfg, "wandb.name") or default
    return name, OmegaConf.select(cfg, "wandb.group") or name


def exploration_label(run_dir: Path, manifest: Optional[Dict[str, Any]] = None, domain: Optional[str] = None) -> str:
    """<method>-<domain>-exploration-seed<N> of the exploration run: from its saved configuration
    (config/exploration.yaml); without it, from what the milestone manifest records (method, domain) or the
    given domain. What nothing records is "unrecorded"; folder names are never used."""
    try:
        identity = exploration_identity(run_dir)
        method, domain, seed = identity["method"], identity["domain"], identity["exploration_seed"]
    except FileNotFoundError:
        recorded = (manifest or {}).get("exploration") or {}
        method = method_label(True, recorded["method"]) if "method" in recorded else \
            "uniform" if recorded.get("intrinsic_reward_enabled") is False else None
        domain, seed = (manifest or {}).get("domain") or domain, None
    return (f"{method or 'unrecorded'}-{domain or 'unrecorded'}-exploration-"
            + (f"seed{seed}" if seed is not None else "seed-unrecorded"))


def init_wandb(cfg: DictConfig, identity: Optional[Dict[str, Any]], name: str, group: str, job_type: str,
               device: torch.device, config: Optional[Dict[str, Any]] = None) -> None:
    """wandb.init: a new run, or the run of `identity` (resume="allow"); system charts of the used GPU only."""
    w = cfg.wandb
    kwargs = dict(mode=w.mode, project=w.project, entity=w.entity, name=name, group=group, tags=w.tags, notes=w.notes,
                  job_type=job_type, config=config)
    if identity is not None:  # the existing run keeps its own name and group
        kwargs.update(id=identity["id"], project=identity.get("project") or w.project,
                      entity=identity.get("entity") or w.entity, resume="allow",
                      name=identity.get("name") or name, group=identity.get("group") or group)
    gpu = physical_gpu_index(device)
    if gpu is not None:  # W&B numbers GPUs like nvidia-smi
        kwargs["settings"] = wandb.Settings(x_stats_gpu_device_ids=[gpu])
    wandb.init(**kwargs)


def run_identity() -> Dict[str, Any]:
    r = wandb.run
    return dict(id=r.id, project=r.project, entity=r.entity, name=r.name, group=r.group, url=r.url)


def define_axes() -> None:
    """Training metrics against the cumulative update axes (the own counters, which restart at every milestone,
    are plotted too); evaluations against the milestone's training env steps."""
    wandb.define_metric(REWARD_CUMULATIVE_AXIS, hidden=True)
    wandb.define_metric("reward_model/train/*", step_metric=REWARD_CUMULATIVE_AXIS)
    wandb.define_metric(POLICY_CUMULATIVE_AXIS, hidden=True)
    wandb.define_metric("actor_critic/train/*", step_metric=POLICY_CUMULATIVE_AXIS)
    wandb.define_metric(EVAL_AXIS, hidden=True)
    wandb.define_metric(f"{PRIMARY_EVAL}/*", step_metric=EVAL_AXIS)
    wandb.define_metric(f"{OTHER_EVAL}/*", step_metric=EVAL_AXIS)
    wandb.define_metric(f"{SEED_RETURNS}/*", step_metric=EVAL_AXIS, hidden=True)
    wandb.define_metric(f"{TRAIN_EVAL}/*", step_metric=POLICY_CUMULATIVE_AXIS)
    wandb.define_metric(f"{TRAIN_EVAL_SEEDS}/*", step_metric=POLICY_CUMULATIVE_AXIS, hidden=True)


def begin_status(activity: str) -> None:
    """The run's current status becomes running for this activity (adaptation or evaluate_only). A
    previous failure is kept as history (status_history/<UTC time>), and its error is no longer
    presented as the current one."""
    previous, error = wandb.summary.get("status"), wandb.summary.get("error")
    if previous == "failed":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        wandb.summary[f"status_history/{stamp}"] = summary_value(dict(
            status="failed", activity=wandb.summary.get("activity") or NOT_RECORDED,
            error=error if error is not None else NOT_RECORDED))
    if error is not None:
        del wandb.summary["error"]
    wandb.summary["status"] = "running"
    wandb.summary["activity"] = activity


def finish_wandb(status: str, error: Optional[BaseException] = None) -> None:
    """completed, or failed with the error as the current one (a killed process stays running)."""
    if wandb.run is None:
        return
    wandb.summary["status"] = status
    if error is not None:
        wandb.summary["error"] = repr(error)[:500]
    wandb.finish(exit_code=0 if error is None else 1)


def log_evaluation(result: Dict[str, Any], path: Path, collected_steps: Optional[int], kind: str,
                   total_updates: int, next_step: int) -> None:
    """A run of one output (from before shared runs, or a standalone evaluate-only run): one W&B row per
    evaluation file, after training at step total_updates, later evaluate-only ones after it (one step per
    earlier evaluation file of the output)."""
    if wandb.run is None:
        return
    files = sorted(Path(path).parent.glob("eval_*.json"), key=lambda p: (p.stat().st_mtime_ns, p.name))
    earlier = sum(1 for p in files if p != Path(path))
    step = max(next_step, server_next_step(), total_updates + earlier)
    primary = protocol_label(files[0])[len("protocol-"):]  # the output's first evaluation: its primary protocol
    namespace = evaluation_namespace(path, primary)
    log_wandb(evaluation_row(result, collected_steps, namespace), step)
    summarize_evaluation(path, result, collected_steps, kind, step, namespace)


def summarize_evaluation(path: Path, result: Dict[str, Any], collected_steps: Optional[int], kind: str, step: int,
                         namespace: str) -> None:
    """The summary records what each evaluation was (after_training, evaluate_only, recovered), its file, step
    and metric namespace, and the seeds and step limit of its protocol."""
    protocol = protocol_label(path)
    wandb.summary[f"evaluations/{Path(path).stem}"] = summary_value(dict(
        kind=kind, step=step, file=str(Path(path).resolve()), protocol=protocol, namespace=namespace,
        seeds=result["seeds"], max_steps=result["max_steps"],
        train_env_steps=collected_steps if collected_steps is not None else NOT_RECORDED))
    wandb.summary[f"evaluation_protocols/{protocol}"] = summary_value(dict(
        seeds=result["seeds"], max_steps=result["max_steps"], namespace=namespace))


# ---------------------------------------------------------------------- the shared W&B run

def wandb_offline(cfg: DictConfig) -> bool:
    """Whether the current run cannot know the server's state (offline mode)."""
    return cfg.wandb.mode == "offline" or bool(getattr(wandb.run, "offline", False))


def server_next_step() -> int:
    """The live append floor, including this attachment's publications (not proof of server receipt)."""
    run = wandb.run
    sdk_step = getattr(run, "step", 0)
    return max(int(getattr(run, "starting_step", 0) or 0),
               int(sdk_step) if isinstance(sdk_step, int) else 0,
               _publication_next if run is _publication_run else 0)


def log_wandb(row: Dict[str, Any], step: int) -> None:
    """Track attempted appends too: an exception may occur after W&B queued the row."""
    global _publication_run, _publication_next
    floor = server_next_step()
    if step < floor:
        raise RuntimeError(f"W&B step {step} is below the live append watermark {floor}")
    _publication_run, _publication_next = wandb.run, max(floor, step + 1)
    wandb.log(row, step=step)


def open_shared_run(cfg: DictConfig, path: Path, name: str, group: str) -> Dict[str, Any]:
    """The record of the shared run (path: shared_run_path), created without starting W&B if absent: its
    identity (a new random id, project, entity, name, group), the next free step, the registered milestones
    and the evaluations with their steps and publication state (evaluation_status). Explicitly set wandb.project/name/group must be the recorded ones: a run
    is never silently renamed or split."""
    w = cfg.wandb
    path = Path(path)
    if path.is_file():
        record = read_json(path, "shared W&B run record")
        if record.get("schema") != SHARED_RUN_SCHEMA:
            raise ValueError(f"{path} is not a shared W&B run record (schema {SHARED_RUN_SCHEMA})")
        identity = record["identity"]
        differ = [f"wandb.{key}={value!r} (recorded: {identity.get(key)!r})"
                  for key, value in (("project", w.project), ("name", w.name), ("group", w.group))
                  if value is not None and value != identity.get(key)]
        if differ:
            raise ValueError(f"{path} records the W&B run {identity['name']!r} ({identity['id']}) shared by this "
                             f"exploration run, task, adaptation seed and member; this command sets {'; '.join(differ)}. "
                             "Use the recorded settings, or move the record aside to start a new run.")
        shared = dict(path=path, record=record)
        migrate_evaluations(shared)
        return record
    record = dict(schema=SHARED_RUN_SCHEMA,
                  identity=dict(id=secrets.token_hex(4), project=w.project, entity=w.entity, name=name, group=group,
                                url=None),
                  selection=dict(task=cfg.downstream.task_name, adaptation_seed=cfg.downstream.seed,
                                 member_index=OmegaConf.select(cfg, "initialization.member_index", default=0)),
                  primary_protocol=configured_protocol(cfg) if cfg.evaluation.after_training else None,
                  next_step=0, cumulative_updates=dict(reward_model=0, actor_critic=0), milestones={}, evaluations={})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return record


def save_shared_identity(shared: Dict[str, Any]) -> None:
    """After wandb.init: the run's identity as W&B reports it (URL, entity) into the record."""
    shared["record"]["identity"].update(run_identity())
    write_json(shared["path"], shared["record"])


def register_milestone(shared: Dict[str, Any], milestone: Any, reward_updates: int, policy_updates: int,
                       fresh: bool, server: int) -> Dict[str, Any]:
    """This milestone's block of W&B steps in the shared run, recorded before anything is logged: its training
    rows (reward model, then PMPO) from first_step and its after-training evaluation at evaluation_step, after
    every step recorded or on the server; and its cumulative update offsets. A resume keeps its block; a new
    training of a milestone registered before (an abandoned attempt) gets a new block (attempt + 1)."""
    record, name = shared["record"], milestone.path.name
    entry = record["milestones"].get(name)
    if entry is not None and not fresh:
        if (entry["reward_updates"], entry["policy_updates"]) != (reward_updates, policy_updates) or \
                entry["identity"] != milestone.manifest["identity"]:
            raise ValueError(f"{shared['path']}: {name} was registered with another milestone or update budget")
        return entry
    first = max(record["next_step"], server)
    totals = record["cumulative_updates"]
    entry = dict(collected_steps=milestone.manifest["collected_steps"], identity=milestone.manifest["identity"],
                 attempt=(entry or {}).get("attempt", 0) + 1, first_step=first, reward_updates=reward_updates,
                 policy_updates=policy_updates, evaluation_step=first + reward_updates + policy_updates,
                 reward_offset=totals["reward_model"], policy_offset=totals["actor_critic"])
    record["milestones"][name] = entry
    record["next_step"] = entry["evaluation_step"] + 1
    totals["reward_model"] += reward_updates
    totals["actor_critic"] += policy_updates
    write_json(shared["path"], record)
    return entry


def evaluation_status(entry: Dict[str, Any]) -> str:
    """assigned (step recorded, maybe never logged), logged (wandb.log returned: queued, not proof that it reached
    the server) or confirmed (found in the server's history). Records written before these states had published:
    true meant logged."""
    if "status" in entry:
        return entry["status"]
    return "logged" if entry.get("published") else "assigned"


def report_protocol(path: Path, result: Dict[str, Any]) -> Dict[str, Any]:
    check_evaluation_config(OmegaConf.create(dict(seeds=result["seeds"], max_steps=result["max_steps"])))
    protocol = dict(id=protocol_id(result["seeds"], result["max_steps"]),
                    seeds=[int(s) for s in result["seeds"]], max_steps=int(result["max_steps"]))
    if protocol_label(path) != "protocol-" + protocol["id"] or result.get("protocol_id", protocol["id"]) != protocol["id"]:
        raise ValueError(f"{path}: evaluation protocol metadata disagrees with its filename")
    return protocol


def evaluation_origin(path: Path, result: Dict[str, Any]) -> str:
    """New reports carry origin. Historical unregistered files use the output's saved protocol only when it
    unambiguously agrees with enabled after-training evaluation; otherwise their origin stays unknown."""
    if result.get("evaluation_kind") in ("after_training", "evaluate_only"):
        return result["evaluation_kind"]
    saved = Path(path).parents[1] / "config.yaml"
    if saved.is_file():
        cfg = OmegaConf.load(saved)
        if OmegaConf.select(cfg, "evaluation.after_training", default=False) and \
                configured_protocol(cfg) == report_protocol(path, result):
            return "after_training"
    return "recovered"


def migrate_evaluations(shared: Dict[str, Any]) -> None:
    """Select historical primary from all recorded after-training entries, including confirmed ones.
    Old namespaces are provisional until server history identifies the actual published namespace."""
    record, root = shared["record"], Path(shared["path"]).parent
    if record.get("primary_protocol") is None:
        for key, entry in sorted(record["evaluations"].items(), key=lambda kv: (
                kv[1].get("original_step", kv[1].get("recovered_from_step", kv[1]["step"])), kv[0])):
            path = root / key
            if entry["kind"] == "after_training" and path.is_file():
                record["primary_protocol"] = report_protocol(path, read_json(path, "evaluation report"))
                break
    for key, entry in record["evaluations"].items():
        if "namespace" not in entry:
            entry["namespace"] = evaluation_namespace(root / key, (record.get("primary_protocol") or {}).get("id"))
            entry["namespace_inferred"] = True
    write_json(shared["path"], record)


def prepare_evaluation(shared: Dict[str, Any], path: Path, result: Dict[str, Any], kind: str,
                       reserved: Optional[int] = None) -> Dict[str, Any]:
    """Durable origin, primary and namespace before evaluation/report publication or any W&B append."""
    record = shared["record"]
    migrate_evaluations(shared)
    protocol = report_protocol(path, result)
    if record.get("primary_protocol") is None and kind == "after_training":
        record["primary_protocol"] = protocol
    key = Path(os.path.relpath(path, Path(shared["path"]).parent)).as_posix()
    entry = record["evaluations"].get(key)
    if entry is None:
        assigned = max(server_next_step(), reserved if reserved is not None else record["next_step"])
        entry = record["evaluations"][key] = dict(
            step=assigned, original_step=assigned,
            kind=kind, status="assigned", attempted=False, protocol=protocol,
            namespace=evaluation_namespace(path, (record.get("primary_protocol") or {}).get("id")))
        record["next_step"] = max(record["next_step"], entry["step"] + 1)
    elif not entry.get("attempted", True) and entry["kind"] != kind and not Path(path).exists():
        # A failed evaluation produced no report. A later evaluate-only command owns its new intent,
        # rather than inheriting the abandoned after-training label and reserved step.
        assigned = max(record["next_step"], server_next_step())
        entry.update(step=assigned, original_step=assigned, kind=kind)
        record["next_step"] = assigned + 1
    write_json(shared["path"], record)
    return entry


def restore_evaluation_summary(shared: Dict[str, Any], path: Path, result: Dict[str, Any],
                               collected_steps: Optional[int], entry: Dict[str, Any]) -> None:
    if wandb.run is not None:
        summarize_evaluation(path, result, collected_steps, entry["kind"], entry["step"], entry["namespace"])
        wandb.summary["evaluation_protocols/primary"] = summary_value(shared["record"].get("primary_protocol") or NOT_RECORDED)


def publish_evaluation(shared: Dict[str, Any], path: Path, result: Dict[str, Any], collected_steps: Optional[int],
                       kind: str, reserved: Optional[int] = None, step: Optional[int] = None) -> None:
    """Only reconciliation may retry a possibly published point. A fresh or proven missing append records
    its immutable namespace and attempt before calling W&B; returned log calls are not receipt evidence."""
    if wandb.run is None:
        return
    record = shared["record"]
    entry = prepare_evaluation(shared, path, result, kind, reserved)
    if evaluation_status(entry) == "confirmed":
        restore_evaluation_summary(shared, path, result, collected_steps, entry)
        return
    if entry.get("attempted", evaluation_status(entry) != "assigned") and step is None:
        # Do not bypass verification by calling publication twice in the same process.
        restore_evaluation_summary(shared, path, result, collected_steps, entry)
        return
    if step is not None and entry["step"] != step:
        entry["recovered_from_step"] = entry["step"]
        entry["step"] = step
    elif entry["step"] < server_next_step():
        if entry.get("attempted", True):
            entry["status"] = "unverified"
            entry["verification"] = "append floor passed the recorded step; receipt not established"
            write_json(shared["path"], record)
            say(f"W&B warning: {path.name} remains unverified; not republished")
            return
        entry["step"] = max(record["next_step"], server_next_step())
    record["next_step"] = max(record["next_step"], entry["step"] + 1)
    entry.update(status="assigned", attempted=True)
    entry.pop("published", None)
    write_json(shared["path"], record)
    log_wandb(evaluation_row(result, collected_steps, entry["namespace"]), entry["step"])
    entry["status"] = "logged"
    entry.pop("verification", None)
    write_json(shared["path"], record)
    restore_evaluation_summary(shared, path, result, collected_steps, entry)


def server_history(shared: Dict[str, Any], offline: bool, low: int, high: int) -> Tuple[Optional[Dict[int, Dict[str, Any]]], str]:
    """The shared run's rows with steps low..high as the W&B server holds them ({step: row}), and where they came
    from; None when they cannot be read (offline, or the server or API unavailable)."""
    if offline:
        return None, "offline: the server's history cannot be read"
    identity = shared["record"]["identity"]
    rng = rng_state()
    try:
        run = wandb.Api(timeout=10).run(f"{identity['entity']}/{identity['project']}/{identity['id']}")
        rows = {int(r["_step"]): r for r in run.scan_history(min_step=low, max_step=high + 1)}
    except Exception as error:  # noqa: BLE001 - any failure to read means: not verified
        return None, f"unavailable ({type(error).__name__}: {error})"[:300]
    finally:
        set_rng_state(rng)
    return rows, "server"


def evaluation_matches(row: Dict[str, Any], path: Path, result: Dict[str, Any], collected_steps: Optional[int],
                       primary: Optional[str], namespace: Optional[str] = None) -> bool:
    """Whether a server row is this evaluation: the mean return in its protocol's namespace and the milestone's
    training env steps."""
    namespace = namespace or evaluation_namespace(path, primary)
    return row.get(f"{namespace}/return_mean") == result["return_mean"] and \
        row.get(EVAL_AXIS) == collected_steps


def reconcile_evaluations(shared: Dict[str, Any], server: int, offline: bool, recover: bool = True) -> Dict[str, Any]:
    """Repair metadata regardless of confirmation. Retry history reads with a bounded wait; a missing old
    point may move only after repeated reads include the server's indexed tail. Empty/lagging/unreadable
    history never establishes absence. Same-step retries preserve uniqueness when that step is appendable.
    Offline points stay explicitly unverified. A finished attachment confirms only, never republishes."""
    migrate_evaluations(shared)
    record, root = shared["record"], Path(shared["path"]).parent
    s = record["selection"]
    candidates = []
    for name, milestone in record["milestones"].items():
        output = downstream_output_dir(root.parent / "milestones" / name, s["task"], s["adaptation_seed"], s["member_index"])
        for path in sorted((output / "evaluations").glob("eval_*.json")):
            result = read_json(path, "evaluation report")
            report_protocol(path, result)
            key = Path(os.path.relpath(path, root)).as_posix()
            entry = record["evaluations"].get(key)
            if entry is None:
                entry = prepare_evaluation(shared, path, result, evaluation_origin(path, result))
            restore_evaluation_summary(shared, path, result, milestone["collected_steps"], entry)
            if evaluation_status(entry) != "confirmed" or entry.get("namespace_inferred"):
                candidates.append((path, result, milestone["collected_steps"], entry))
    counts = dict(confirmed=0, recovered=0, unverified=0)
    if not candidates:
        return dict(counts, history="nothing to verify")
    attempted = [e["step"] for _, _, _, e in candidates if e.get("attempted", True)]
    history, source, tail_reads = {}, "server", 0
    tail = max(server - 1, server_next_step() - 1)
    if attempted:
        for attempt in range(HISTORY_ATTEMPTS):
            history_read, source = server_history(shared, offline, min(attempted), max(tail, max(attempted)))
            if history_read is None:
                if offline:
                    history = None
                    break
                if attempt + 1 < HISTORY_ATTEMPTS:
                    time.sleep(HISTORY_RETRY_SECONDS)
                elif not history:
                    history = None
                continue
            history.update(history_read)
            tail_reads += int(tail >= 0 and tail in history_read)
            if all(e["step"] in history for _, _, _, e in candidates if e.get("attempted", True)):
                break
            if attempt + 1 < HISTORY_ATTEMPTS:
                time.sleep(HISTORY_RETRY_SECONDS)
    pending = []
    for path, result, collected_steps, entry in candidates:
        row = history.get(entry["step"]) if history is not None else None
        namespace = entry["namespace"]
        if row is not None and entry.get("namespace_inferred"):
            for possible in (namespace, PRIMARY_EVAL, f"{OTHER_EVAL}/{protocol_label(path)}", f"eval/{protocol_label(path)}"):
                if row.get(f"{possible}/return_mean") == result["return_mean"] and row.get(EVAL_AXIS) == collected_steps:
                    namespace = entry["namespace"] = possible
                    entry.pop("namespace_inferred", None)
                    break
        matched = row is not None and evaluation_matches(row, path, result, collected_steps, None, namespace)
        if matched:
            entry["status"] = "confirmed"
            entry.pop("verification", None)
            entry.pop("published", None)
            counts["confirmed"] += 1
        elif evaluation_status(entry) == "confirmed":
            # A historical namespace may be unknown, but an earlier receipt confirmation remains proof.
            # A lagging scan must never revoke it and turn this point into a retry candidate.
            entry["verification"] = "historical publication namespace unverified"
            counts["unverified"] += 1
        elif recover and not entry.get("attempted", True):
            pending.append((max(entry["step"], server_next_step()), path, result, collected_steps, entry))
        elif recover and history is not None and (entry["step"] >= server_next_step() or
                                                  tail_reads == HISTORY_ATTEMPTS):
            pending.append((entry["step"] if entry["step"] >= server_next_step() else
                            max(record["next_step"], server_next_step()), path, result, collected_steps, entry))
        else:
            entry["status"] = "unverified"
            entry["verification"] = source if history is None else "receipt or indexed absence uncertain after bounded verification"
            counts["unverified"] += 1
        restore_evaluation_summary(shared, path, result, collected_steps, entry)
    write_json(shared["path"], record)
    for step, path, result, collected_steps, entry in sorted(pending, key=lambda item: item[0]):
        publish_evaluation(shared, path, result, collected_steps, entry["kind"], step=max(step, server_next_step()))
        say(f"W&B: logged the evaluation {path.name} (new or verified missing on the server)")
        counts["recovered"] += 1
    if counts["unverified"] and recover:
        say(f"W&B warning: {counts['unverified']} evaluation(s) unverified ({source}); neither confirmed nor logged again")
    summary = dict(counts, history=source)
    if wandb.run is not None:
        wandb.summary["evaluation_publication"] = summary_value(summary)
    return summary


def exploration_seed(milestone_path: Path, manifest: Dict[str, Any]) -> Any:
    """The exploration seed from the run configuration the manifest refers to (run_config), if it is
    there and fixed; otherwise labelled. Milestone manifests do not record the seed themselves."""
    path = Path(milestone_path) / manifest.get("run_config", "")
    if not manifest.get("run_config") or not path.is_file():
        return NOT_RECORDED + " (the exploration run configuration is not available)"
    seed = OmegaConf.select(OmegaConf.load(path), "common.seed")
    return seed if isinstance(seed, int) else NOT_RECORDED + " (common.seed was null: drawn at random)"


def configured_protocol(cfg: DictConfig) -> Dict[str, Any]:
    """The configured evaluation protocol: its identifier (as in evaluation file names), seeds and step limit."""
    e = cfg.evaluation
    return dict(id=protocol_id(e.seeds, e.max_steps), seeds=[int(s) for s in e.seeds], max_steps=int(e.max_steps))


def evaluation_protocol(c: DictConfig) -> Dict[str, Any]:
    return dict(protocol=protocol_id(c.seeds, c.max_steps), seeds=list(c.seeds), max_steps=int(c.max_steps),
                after_training=bool(c.get("after_training", True)), policy="deterministic (mean action)",
                return_convention=RETURN_CONVENTION)


def recover_metrics_log(path: Path, committed_bytes: Optional[int] = None,
                        committed_sha256: Optional[str] = None) -> Optional[Path]:
    """Repair a log whose last row a crash cut short; returns the recovery file, if any.
    Complete rows (including updates newer than the checkpoint) stay unchanged; the cut
    bytes are kept verbatim in metrics.jsonl.interrupted-<n>. Running it again is a no-op.
    A committed boundary must end on an intact complete row; the prefix checksum also detects
    readable same-length changes. None is for standalone legacy
    repair only; training resume refuses checkpoints without a recorded boundary."""
    if committed_bytes is not None and (type(committed_bytes) is not int or committed_bytes < 0):
        raise ValueError(f"{path}: invalid committed metrics boundary {committed_bytes!r}")
    if not path.is_file():
        if committed_bytes:
            raise ValueError(f"{path}: missing committed metrics history ({committed_bytes} bytes)")
        return None
    data = path.read_bytes()
    if committed_bytes is not None and (len(data) < committed_bytes or
                                        (committed_bytes and data[committed_bytes - 1:committed_bytes] != b"\n")):
        raise ValueError(f"{path}: damaged committed metrics history (boundary {committed_bytes} bytes)")
    if committed_sha256 is not None and hashlib.sha256(data[:committed_bytes]).hexdigest() != committed_sha256:
        raise ValueError(f"{path}: damaged committed metrics history (prefix checksum differs)")
    *rows, tail = data.split(b"\n")
    offset = 0
    for number, row in enumerate(rows, start=1):
        try:
            if not isinstance(json.loads(row), dict):
                raise ValueError("metrics record is not an object")
        except ValueError:
            committed = committed_bytes is not None and offset < committed_bytes
            raise ValueError(f"{path}: {'committed ' if committed else ''}row {number} is corrupt; not resuming over it") from None
        offset += len(row) + 1
    if not tail.strip():
        return None
    try:
        if not isinstance(json.loads(tail), dict):
            raise ValueError("metrics record is not an object")
    except ValueError:
        pass
    else:
        with open(path, "ab") as f:  # a complete uncommitted record that lost only its newline
            f.write(b"\n")
            f.flush()
            os.fsync(f.fileno())
        return None
    number = 1
    while path.with_name(f"{path.name}.interrupted-{number}").exists():
        number += 1
    recovery = path.with_name(f"{path.name}.interrupted-{number}")
    with open(recovery, "xb") as f:
        f.write(tail)
        f.flush()
        os.fsync(f.fileno())
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data[:len(data) - len(tail)])
    tmp.replace(path)
    say(f"Recovered an interrupted metrics row into {recovery}")
    return recovery


def normalized_saved_config(saved: Dict[str, Any]) -> Dict[str, Any]:
    """A saved downstream config as the current code reads it: configs from before ensemble
    milestones have no initialization.member_index, which meant the only denoiser (member 0).
    Returns a copy; the saved file is not changed."""
    saved = deepcopy(saved)
    saved.setdefault("initialization", {}).setdefault("member_index", 0)
    # Configs from before actor_critic.training.reward_divisor: the predicted reward was used as is (divisor 1).
    training = (saved.get("actor_critic") or {}).get("training")
    if isinstance(training, dict):
        training.setdefault("reward_divisor", 1.0)
    # Configs from before downstream.policy_env: the controller always learned in imagination.
    # (Only a full downstream section, which always names its task, gets the default.)
    downstream = saved.get("downstream")
    if isinstance(downstream, dict) and "task_name" in downstream:
        downstream.setdefault("policy_env", "imagination")
    return saved


def changed_settings(saved: Dict[str, Any], current: Dict[str, Any], prefix: str = "") -> List[str]:
    keys = []
    for key in sorted(set(saved) | set(current)):
        name = f"{prefix}{key}"
        if name in RESUME_MAY_CHANGE:
            continue
        a, b = saved.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            keys += changed_settings(a, b, f"{name}.")
        elif a != b:
            keys.append(name)
    return keys


def action_spec(domain_name: str, task_name: str) -> Dict[str, Any]:
    """Action dimension and bounds. The dm_control environment is built only to read its
    action spec, then closed; it is never reset or stepped."""
    spec_env = suite.load(domain_name, task_name)
    try:
        spec = spec_env.action_spec()
    finally:
        spec_env.close()
    return dict(continuous_action_dim=int(np.prod(spec.shape)), action_low=spec.minimum.tolist(),
                action_high=spec.maximum.tolist())


# ---------------------------------------------------------------------- evaluation

# Evaluation episodes step and render in a separate process (envs/remote_env.py): on nano5 the first render inside
# the training process sometimes hung for good, while fresh processes always rendered. Any one call to that process
# (its start and first EGL context included) may take EVAL_ENV_TIMEOUT seconds; a longer one kills it. Then, or if the
# process dies by itself (on nano5 it was once killed mid-episode after ~36 min of training), the
# episode is replayed from its seed in a new process (deterministic actions: the same result), at most
# EVAL_EPISODE_ATTEMPTS times in all.
EVAL_ENV_TIMEOUT = 120.0
EVAL_EPISODE_ATTEMPTS = 3

@torch.no_grad()
def evaluate_policy(model: PMPOBeta, env_cfg: DictConfig, task_name: str, seeds: List[int],
                    max_steps: int) -> Dict[str, Any]:
    """One episode per seed in the real `task_name`, with the milestone's image size,
    camera, action repeat and time limit, and deterministic (mean) PMPO actions. Nothing is
    stored or trained; global RNG states and the model's mode are restored afterwards."""
    rng = rng_state()
    modes = {name: module.training for name, module in model.named_modules()}  # mixed (e.g. frozen prior)
    model.eval()
    episodes = []
    pbar = Progress(total=len(seeds), desc="Evaluation", unit="ep")  # the seeds are in the banner and the report
    process = None  # the environment process (envs/remote_env.py), shared by the episodes until a call times out
    try:
        for seed in seeds:
            for attempt in range(1, EVAL_EPISODE_ATTEMPTS + 1):
                if process is None:
                    process = EnvProcess(EVAL_ENV_TIMEOUT)
                try:
                    episodes.append(evaluation_episode(process, model, env_cfg, task_name, int(seed), max_steps))
                    break
                except EnvProcessLost as error:  # hung and killed, or died: replay the episode in a new process
                    process = None
                    if attempt == EVAL_EPISODE_ATTEMPTS:
                        raise
                    say(f"Evaluation: seed {seed}, attempt {attempt} of {EVAL_EPISODE_ATTEMPTS}: {error}; "
                        "replaying the episode in a new environment process")
            pbar.update(1)
    finally:
        if process is not None:
            process.close()
        pbar.close()
        for name, module in model.named_modules():
            module.training = modes[name]
        set_rng_state(rng)
    returns = np.array([e["episode_return"] for e in episodes])
    return dict(task_name=task_name, domain_name=env_cfg.domain_name, seeds=[int(s) for s in seeds],
                max_steps=int(max_steps), action_repeat=int(env_cfg.action_repeat),
                policy=deterministic_policy_description(model.cfg.actor_distribution),
                return_convention=RETURN_CONVENTION, episodes=episodes,
                return_mean=float(returns.mean()), return_median=float(np.median(returns)),
                return_std=float(returns.std()), return_min=float(returns.min()), return_max=float(returns.max()))


def evaluation_episode(process: EnvProcess, model: PMPOBeta, env_cfg: DictConfig, task_name: str, seed: int,
                       max_steps: int) -> Dict[str, Any]:
    """One evaluation episode: the environment steps and renders in `process`; the policy runs here."""
    process.make(domain_name=env_cfg.domain_name, task_names=[task_name], size=env_cfg.size,
                 camera_id=env_cfg.camera_id, action_repeat=env_cfg.action_repeat, time_limit=env_cfg.time_limit,
                 seed=seed)
    image, _ = process.reset(seed)
    history = FrameHistory(frame_tensor(image, model.device), model.frame_stack)  # new episode
    total, terminated, truncated = 0.0, False, False
    for length in range(1, max_steps + 1):
        action = model.sample_action(model.actor(history.state), deterministic=True)
        image, reward, terminated, truncated, _ = process.step(action[0].cpu().numpy())
        total += float(reward)
        if terminated or truncated:
            break
        history.advance(frame_tensor(image, model.device), torch.tensor([False], device=model.device))
    return dict(seed=seed, episode_return=total, length=length, terminated=bool(terminated), truncated=bool(truncated),
                step_limit=not (terminated or truncated))


def frame_tensor(image: np.ndarray, device: torch.device) -> torch.Tensor:
    # Same conversion as TorchEnv: uint8 HWC -> float in [-1, 1], NCHW.
    # Rendered frames can have negative strides; the vector env's np.stack copies them too.
    image = np.ascontiguousarray(image)[None]
    return torch.tensor(image, device=device).div(255).mul(2).sub(1).permute(0, 3, 1, 2).contiguous()


def save_evaluation(output_dir: Path, result: Dict[str, Any], policy_state: Dict[str, Any],
                    kind: Optional[str] = None) -> Path:
    """Write to evaluations/, named by policy weights and protocol; never overwritten."""
    path = evaluation_path(output_dir, result["task_name"], result["seeds"], result["max_steps"], policy_state)
    policy = path.stem.split("_policy-")[1].split("_protocol-")[0]
    if path.exists():
        raise FileExistsError(f"Evaluation {path} already exists; not overwriting it")
    path.parent.mkdir(exist_ok=True)
    write_json(path, dict(result, policy_sha256_prefix=policy, protocol_id=protocol_label(path)[len("protocol-"):],
                          **({"evaluation_kind": kind} if kind is not None else {})))
    return path


def seed_span(seeds: List[int], dash: str) -> str:
    """Evaluation seeds as shown in the terminal: "3001-3030" for a consecutive run, else listed."""
    seeds = [int(s) for s in seeds]
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[0] + len(seeds))):
        return f"{seeds[0]}{dash}{seeds[-1]}"
    return ", ".join(map(str, seeds))


def report_evaluation(result: Dict[str, Any], path: Path) -> None:
    """The terminal summary of an evaluation (per-seed returns stay in its file)."""
    values = " | ".join(f"{name} {result[f'return_{name}']:.2f}" for name in ("max", "median", "mean", "min", "std"))
    say(f"Evaluation summary: {values}")
    say(f"Evaluation saved: > {Path(path).resolve()}")


def evaluate_saved_output(cfg: DictConfig) -> Path:
    """Evaluation-only: evaluate the final policy of a completed downstream output (also
    weights-only outputs from before checkpoints existed)."""
    check_evaluation_config(cfg.evaluation)
    task_name, seed = cfg.downstream.task_name, cfg.downstream.seed
    output_dir = downstream_output_dir(Path(cfg.initialization.milestone_path), task_name, seed,
                                       OmegaConf.select(cfg, "initialization.member_index", default=0))
    if downstream_summary(output_dir) is None:
        raise FileNotFoundError(f"No completed downstream output at {output_dir} (no {SUMMARY_FILE})")
    saved = OmegaConf.load(output_dir / "config.yaml")
    use_cuda = cfg.common.devices != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda", 0) if use_cuda else torch.device("cpu")
    model = PMPOBeta(instantiate(saved.agent.actor_critic, **action_spec(saved.env.train.domain_name, task_name)))
    # Trusted, locally written weights (PMPO's RNG state is numpy objects): weights_only=False.
    model.load_state_dict(torch.load(output_dir / "actor_critic.pt", map_location=device, weights_only=False))
    model.to(device)
    # Refused before anything runs (and before W&B): an existing evaluation is never a failed run.
    existing = evaluation_path(output_dir, task_name, cfg.evaluation.seeds, cfg.evaluation.max_steps, model.state_dict())
    if existing.exists():
        raise FileExistsError(f"Evaluation {existing} already exists; not overwriting it")
    logged = None
    if OmegaConf.select(cfg, "wandb.mode", default="disabled") != "disabled":
        logged = start_saved_evaluation(cfg, output_dir, saved, device)  # status running
    if logged is not None and logged["shared"] is not None:
        prepare_evaluation(logged["shared"], existing,
                           dict(seeds=list(cfg.evaluation.seeds), max_steps=cfg.evaluation.max_steps), "evaluate_only")
    try:
        result = evaluate_policy(model, saved.env.train, task_name, cfg.evaluation.seeds, cfg.evaluation.max_steps)
        path = save_evaluation(output_dir, result, model.state_dict(), "evaluate_only")
        report_evaluation(result, path)
        if logged is not None:
            if logged["shared"] is not None:  # the next free step of the shared run
                publish_evaluation(logged["shared"], path, result, logged["steps"], "evaluate_only")
            else:
                log_evaluation(result, path, logged["steps"], "evaluate_only", logged["total"], 0)
            wandb.summary["last_evaluate_only"] = summary_value(dict(
                file=str(Path(path).resolve()), seeds=result["seeds"], max_steps=result["max_steps"]))
    except BaseException as error:
        finish_wandb("failed", error)
        raise
    finish_wandb("completed")
    if logged is not None and logged["shared"] is not None:  # confirm what the server holds; nothing is logged
        reconcile_evaluations(logged["shared"], 0, cfg.wandb.mode == "offline", recover=False)
    return path


def start_saved_evaluation(cfg: DictConfig, output_dir: Path, saved: DictConfig, device: torch.device) -> Dict[str, Any]:
    """Evaluate-only to W&B: the shared run the milestone is registered in (its record, shared_run_path;
    its evaluations are first reconciled with the server's history), else the output's own run (wandb_run.json, from before shared
    runs), else a new run of job type evaluate-only; its status becomes running (begin_status). Everything
    comes from the completed output and the record; the milestone itself is not read. Returns the evaluation
    row's axis value, the update count and the shared run (None: a run of its own)."""
    summary = downstream_summary(output_dir) or {}
    recorded = summary.get("milestone") or {}
    steps = recorded.get("collected_steps")
    milestone_path = Path(cfg.initialization.milestone_path)
    member = recorded.get("member_index", 0)
    name, group = run_names(cfg, milestone_path, member, None, domain=saved.env.train.domain_name)
    total = sum((summary.get("num_updates") or {}).values())
    path = shared_run_path(milestone_path, cfg.downstream.task_name, cfg.downstream.seed, member)
    if path.is_file() and milestone_path.name in read_json(path, "shared W&B run record").get("milestones", {}):
        shared = dict(path=path, record=open_shared_run(cfg, path, name, group))
        init_wandb(cfg, shared["record"]["identity"], name, group, "evaluate-only", device)
        save_shared_identity(shared)
        define_axes()
        begin_status("evaluate_only")
        reconcile_evaluations(shared, server_next_step(), wandb_offline(cfg))
        return dict(steps=steps, total=total, shared=shared)
    path_identity = output_dir / "wandb_run.json"
    identity = json.loads(path_identity.read_text()) if path_identity.is_file() else None
    config = None
    if identity is None:
        config = dict(config=OmegaConf.to_container(saved), provenance=dict(
            domain=saved.env.train.domain_name, task=summary.get("task_name"), adaptation_seed=summary.get("seed"),
            exploration=dict(method=NOT_RECORDED + " in the saved output", seed=NOT_RECORDED + " in the saved output"),
            milestone=dict(name=milestone_path.name, collected_steps=steps if steps is not None else NOT_RECORDED,
                           identity=recorded.get("identity", NOT_RECORDED)),
            denoiser_member=dict(index=member, sha256=recorded.get("member_sha256", NOT_RECORDED)),
            output=str(output_dir.resolve()), evaluation=evaluation_protocol(cfg.evaluation),
            note="evaluate-only run: the output has no W&B adaptation run (wandb_run.json)"))
    if identity is None and not OmegaConf.select(cfg, "wandb.name"):  # an explicit name is used exactly
        name += "-evaluate-only"
    init_wandb(cfg, identity, name, group, "evaluate-only", device, config)
    define_axes()
    begin_status("evaluate_only")
    return dict(steps=steps, total=total, shared=None)
