import argparse
import csv
from itertools import count
import json
import signal
from statistics import median
from curriculum import Curriculum, lesson_catalog, restart_progress
from env import REWARD_VERSION, SkyhookEnv


def load_agent(state, env, config, checkpoint, agent_class):
    agent = agent_class(len(state), env.action_count, config)
    if checkpoint:
        old_size = checkpoint["observation_size"]
        if (checkpoint["algorithm"] != "PPO" or old_size not in (len(state), len(state) - 15, len(state) - 25, len(state) - 29)
                or checkpoint["action_count"] != env.action_count):
            raise ValueError("Checkpoint does not match the current PPO environment")
        weights = dict(checkpoint["model"])
        if old_size != len(state):
            first = weights["features.0.weight"]
            expanded = first.new_zeros((first.shape[0], len(state)))
            expanded[:, :old_size] = first
            weights["features.0.weight"] = expanded
        agent.model.load_state_dict(weights)
        if not all(parameter.isfinite().all() for parameter in agent.model.parameters()):
            raise ValueError("Checkpoint contains non-finite PPO weights")
    return agent


def run(root, config):
    curriculum = config["curriculum"]
    _, lesson_names, _ = lesson_catalog(config)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restart-curriculum", action="store_true",
                      help="Keep the trained model and start again at the swing lesson")
    mode.add_argument("--practice", choices=lesson_names,
                        help="Focus training on a previously unlocked lesson")
    args = parser.parse_args()
    if args.restart_curriculum and not config["isTrain"]:
        parser.error("--restart-curriculum requires isTrain=true")
    if args.practice and not config["isTrain"]:
        parser.error("--practice requires isTrain=true")

    import torch
    from agent import PPOAgent
    from replayBuffer import ReplayBuffer

    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    runs = root / "training_runs"
    checkpoint_path = max(
        runs.glob("*/checkpoint.pt"),
        key=lambda path: path.stat().st_mtime_ns,
        default=runs / "current" / "checkpoint.pt",
    )
    run = checkpoint_path.parent
    checkpoint = (
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint_path.is_file() else {}
    )
    if not config["isTrain"]:
        if not checkpoint:
            raise SystemExit(f"No PPO checkpoint found in {runs}. Train the agent first.")
        playback = {**config, "headless": False}
        stage = 3
        try:
            with SkyhookEnv(playback) as env:
                state, mask = env.reset(stage)
                agent = load_agent(state, env, playback, checkpoint, PPOAgent)
                agent.model.eval()
                print(f"AI play at 1x | checkpoint: {checkpoint_path}", flush=True)
                scores = []
                while True:
                    action, _, _ = agent.decide(state, mask)
                    state, mask, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        scores.append(info["score"])
                        print(f"Game {len(scores)}: score={scores[-1]} best={max(scores)} "
                              f"median={median(scores):g} end={info.get('reason')}", flush=True)
                        state, mask = env.reset(stage)
        except KeyboardInterrupt:
            print("AI play stopped.")
        return

    if args.restart_curriculum:
        if not checkpoint:
            parser.error("--restart-curriculum requires an existing checkpoint")
        checkpoint = restart_progress(checkpoint)
        print("Restarting curriculum at swing with the existing PPO model.", flush=True)

    course = Curriculum(config, checkpoint)
    completed = checkpoint.get("episode", 0)
    practice = course.names.get(args.practice)
    initial_lesson = practice or course.active
    if practice and not course.unlocked(practice):
        parser.error("--practice requires an already unlocked lesson")
    if course.done and not practice:
        print("Curriculum completed. Set isTrain=false to play the full game.")
        return
    memory = ReplayBuffer()
    log_path = run / "episodes.csv"
    if log_path.is_file():
        with log_path.open(newline="", encoding="utf-8") as log:
            rows = list(csv.DictReader(log))
        committed = [row for row in rows if row["episode"] and int(row["episode"]) <= completed]
        if len(committed) != len(rows):
            temporary_log = run / "episodes.tmp"
            with temporary_log.open("w", newline="", encoding="utf-8") as log:
                writer = csv.DictWriter(log, fieldnames=["episode", "stage", "steps", "reward", "success", "score"])
                writer.writeheader()
                writer.writerows(committed)
            temporary_log.replace(log_path)
        if "successes" not in checkpoint and (course.stage != 4 or "boss_index" in checkpoint):
            legacy_name = curriculum[course.stage]["name"]
            course.successes.extend(int(row["success"]) for row in committed if row["stage"] == legacy_name)
    if checkpoint.get("reward_version") == REWARD_VERSION:
        memory.samples = checkpoint.get("rollout", [])
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True


    def run_training():
        nonlocal completed
        with SkyhookEnv(config) as env:
            state, mask = env.reset(*initial_lesson)
            agent = load_agent(state, env, config, checkpoint, PPOAgent)
            if checkpoint:
                if checkpoint["observation_size"] == len(state):
                    agent.optimizer.load_state_dict(checkpoint["optimizer"])
                if "rng_state" in checkpoint:
                    torch.set_rng_state(checkpoint["rng_state"])
                print(f"Resuming at episode {completed + 1}, stage {course.name(course.active)}", flush=True)
            run.mkdir(parents=True, exist_ok=True)
            (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            print(f"Training files: {run}", flush=True)

            def save(episode):
                temporary = run / "checkpoint.tmp"
                torch.save({
                    "model": agent.model.state_dict(), "optimizer": agent.optimizer.state_dict(),
                    **course.checkpoint_fields(),
                    "episode": episode, "observation_size": len(state),
                    "action_count": env.action_count, "algorithm": "PPO",
                    "rollout": memory.samples,
                    "rng_state": torch.get_rng_state(), "reward_version": REWARD_VERSION,
                }, temporary)
                temporary.replace(checkpoint_path)

            with log_path.open("a", newline="", encoding="utf-8") as log:
                writer = csv.writer(log)
                if log.tell() == 0:
                    writer.writerow(["episode", "stage", "steps", "reward", "success", "score"])
                first_episode = completed + 1
                for episode in count(first_episode):
                    if stopping:
                        break
                    selected = course.select(episode, practice, lambda n: torch.randint(n, ()).item())
                    episode_stage, _ = selected
                    if episode != first_episode or selected != initial_lesson:
                        state, mask = env.reset(*selected)
                    counts_for_promotion = not practice and selected == course.active
                    total = 0.0
                    for step in range(1, curriculum[episode_stage]["max_steps"] + 1):
                        action, log_prob, value = agent.decide(state, mask)
                        obs, next_mask, reward, terminated, truncated, info = env.step(action)
                        next_value = 0.0 if terminated else agent.value(obs)
                        memory.add(state, mask, action, log_prob, value, reward,
                                   next_value, terminated, truncated)
                        state, mask = obs, next_mask
                        total += reward
                        if len(memory) >= config["rollout_steps"]:
                            agent.train(memory)
                        if terminated or truncated:
                            break
                    success = info["success"]
                    promoted = counts_for_promotion and course.record(success)
                    name = course.name(selected)
                    if not counts_for_promotion:
                        name = f"practice/{args.practice}" if practice else f"review/{name}"
                    writer.writerow([episode, name, step, round(total, 4), int(success), info["score"]])
                    log.flush()
                    completed = episode
                    rate = course.rate
                    print(f"{episode:4d} {name:8s} steps={step:4d} reward={total:8.2f} success={rate:.0%}", flush=True)
                    if promoted:
                        if len(memory):
                            agent.train(memory)
                        course.advance()
                        if course.done:
                            print("Curriculum complete. Set isTrain=false to play.", flush=True)
                            break
                        print(f"Curriculum: {course.name(course.active)}", flush=True)
                        save(completed)
                    if completed % config["save_every_episodes"] == 0:
                        save(completed)
                log.flush()
                save(completed)
                print(f"Training stopped at episode {completed}. Checkpoint saved.", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        run_training()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
