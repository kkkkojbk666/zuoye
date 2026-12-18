"""
基于遗传算法的半导体晶圆制造生产调度优化
简化模型：置换流水车间 + 每阶段两台相同并行设备
运行：python main.py
"""
from __future__ import annotations
import csv
import random
import statistics
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
N_JOBS = 30
N_STAGES = 4
MACHINES_PER_STAGE = 2
POP_SIZE = 80
GENERATIONS = 250
CROSSOVER_RATE = 0.90
MUTATION_RATE = 0.20
ELITE_SIZE = 4
REPEATS = 10
BASE_SEED = 2026


def generate_instance(seed=BASE_SEED):
    """生成可复现实验数据；processing[j][s] 表示批次j在阶段s的加工时间。"""
    rng = random.Random(seed)
    processing = [
        [rng.randint(35, 100) for _ in range(N_STAGES)]
        for _ in range(N_JOBS)
    ]
    # 交期根据各批次总加工量设置，形成有松有紧的交期压力。
    due_dates = []
    for row in processing:
        total = sum(row)
        due_dates.append(int(total * rng.uniform(1.65, 2.45) + 80))
    release_dates = [rng.randint(0, 50) for _ in range(N_JOBS)]
    return processing, due_dates, release_dates


def decode(sequence, processing, release_dates):
    """
    按给定批次优先顺序解码调度。
    每个阶段按 sequence 依次安排作业；选择该阶段最早空闲的设备。
    作业还必须等待上一阶段完成和自身释放时间。
    """
    stage_machine_available = [[0] * MACHINES_PER_STAGE for _ in range(N_STAGES)]
    completion = [[0] * N_STAGES for _ in range(N_JOBS)]
    start_times = [[0] * N_STAGES for _ in range(N_JOBS)]

    for stage in range(N_STAGES):
        for job in sequence:
            machine = min(range(MACHINES_PER_STAGE),
                          key=lambda m: stage_machine_available[stage][m])
            machine_ready = stage_machine_available[stage][machine]
            previous_stage_finish = completion[job][stage - 1] if stage > 0 else 0
            ready = max(machine_ready, previous_stage_finish, release_dates[job])
            start = ready
            finish = start + processing[job][stage]
            stage_machine_available[stage][machine] = finish
            start_times[job][stage] = start
            completion[job][stage] = finish

    job_completion = [completion[j][-1] for j in range(N_JOBS)]
    makespan = max(job_completion)
    return makespan, job_completion, start_times, completion


def evaluate(sequence, processing, release_dates):
    return decode(sequence, processing, release_dates)[0]


def fifo_sequence(release_dates):
    return sorted(range(N_JOBS), key=lambda j: (release_dates[j], j))


def spt_sequence(processing):
    return sorted(range(N_JOBS), key=lambda j: (sum(processing[j]), j))


def edd_sequence(due_dates):
    return sorted(range(N_JOBS), key=lambda j: (due_dates[j], j))


def order_crossover(p1, p2, rng):
    """Order Crossover (OX),适用于排列编码。"""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [-1] * n
    child[a:b+1] = p1[a:b+1]
    remaining = [gene for gene in p2 if gene not in child]
    k = 0
    for i in list(range(b+1, n)) + list(range(0, a)):
        child[i] = remaining[k]
        k += 1
    return child


def mutate(sequence, rng):
    child = sequence.copy()
    i, j = rng.sample(range(len(child)), 2)
    child[i], child[j] = child[j], child[i]
    return child


def tournament_select(population, fitnesses, rng, k=3):
    candidates = rng.sample(range(len(population)), k)
    winner = min(candidates, key=lambda idx: fitnesses[idx])
    return population[winner]


def genetic_algorithm(processing, release_dates, seed,
                      pop_size=POP_SIZE, generations=GENERATIONS):
    rng = random.Random(seed)
    base = list(range(N_JOBS))
    population = []
    for _ in range(pop_size):
        perm = base.copy()
        rng.shuffle(perm)
        population.append(perm)

    best_sequence = None
    best_fitness = float("inf")
    history = []

    for gen in range(generations):
        fitnesses = [evaluate(ind, processing, release_dates) for ind in population]
        ranked = sorted(range(pop_size), key=lambda i: fitnesses[i])
        if fitnesses[ranked[0]] < best_fitness:
            best_fitness = fitnesses[ranked[0]]
            best_sequence = population[ranked[0]].copy()
        history.append(best_fitness)

        new_population = [population[i].copy() for i in ranked[:ELITE_SIZE]]
        while len(new_population) < pop_size:
            p1 = tournament_select(population, fitnesses, rng)
            p2 = tournament_select(population, fitnesses, rng)
            if rng.random() < CROSSOVER_RATE:
                child = order_crossover(p1, p2, rng)
            else:
                child = p1.copy()
            if rng.random() < MUTATION_RATE:
                child = mutate(child, rng)
            new_population.append(child)
        population = new_population

    # 检查最后一代，防止遗漏最后一代最优个体
    for ind in population:
        score = evaluate(ind, processing, release_dates)
        if score < best_fitness:
            best_fitness, best_sequence = score, ind.copy()
    return best_sequence, best_fitness, history


def calculate_metrics(sequence, processing, due_dates, release_dates):
    makespan, job_completion, starts, completion = decode(sequence, processing, release_dates)
    tardiness = [max(0, job_completion[j] - due_dates[j]) for j in range(N_JOBS)]
    total_processing = sum(sum(row) for row in processing)
    total_capacity_time = makespan * N_STAGES * MACHINES_PER_STAGE
    utilization = total_processing / total_capacity_time if total_capacity_time else 0
    avg_flow_time = sum(job_completion[j] - release_dates[j] for j in range(N_JOBS)) / N_JOBS
    return {
        "makespan": makespan,
        "total_tardiness": sum(tardiness),
        "late_jobs": sum(t > 0 for t in tardiness),
        "average_flow_time": avg_flow_time,
        "utilization": utilization,
    }


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    processing, due_dates, release_dates = generate_instance()

    baseline_sequences = {
        "FIFO": fifo_sequence(release_dates),
        "SPT": spt_sequence(processing),
        "EDD": edd_sequence(due_dates),
    }
    baseline_metrics = {
        name: calculate_metrics(seq, processing, due_dates, release_dates)
        for name, seq in baseline_sequences.items()
    }

    ga_runs = []
    histories = []
    best_seq, best_score = None, float("inf")
    for run in range(REPEATS):
        seq, score, history = genetic_algorithm(
            processing, release_dates, BASE_SEED + 100 + run
        )
        ga_runs.append(calculate_metrics(seq, processing, due_dates, release_dates))
        histories.append(history)
        if score < best_score:
            best_seq, best_score = seq, score

    ga_mean = {
        key: statistics.mean(item[key] for item in ga_runs)
        for key in ga_runs[0]
    }
    ga_std = {
        key: statistics.stdev(item[key] for item in ga_runs) if REPEATS > 1 else 0
        for key in ga_runs[0]
    }
    rows = []
    for name, metrics in baseline_metrics.items():
        rows.append({"algorithm": name, **metrics, "makespan_std": 0})
    rows.append({"algorithm": "GA_mean_10_runs", **ga_mean,
                 "makespan_std": ga_std["makespan"]})

    with (out / "algorithm_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 收敛曲线：10次独立运行的每代最优值平均
    avg_history = [
        statistics.mean(hist[g] for hist in histories)
        for g in range(GENERATIONS)
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, GENERATIONS + 1), avg_history, linewidth=1.8,
            label="GA (mean best-so-far, 10 runs)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Makespan (lower is better)")
    ax.set_title("Genetic algorithm convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ga_convergence.png", dpi=180)
    plt.close(fig)

    # 比较图
    labels = ["FIFO", "SPT", "EDD", "GA (10-run mean)"]
    vals = [baseline_metrics["FIFO"]["makespan"],
            baseline_metrics["SPT"]["makespan"],
            baseline_metrics["EDD"]["makespan"],
            ga_mean["makespan"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, vals)
    ax.set_ylabel("Makespan")
    ax.set_title("Scheduling algorithm comparison")
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{val:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out / "makespan_comparison.png", dpi=180)
    plt.close(fig)

    # 最优染色体的批次优先顺序可视化
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, N_JOBS + 1), [j + 1 for j in best_seq])
    ax.set_xlabel("Priority position")
    ax.set_ylabel("Wafer lot ID")
    ax.set_title("Best GA chromosome (lot priority sequence)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "best_ga_sequence.png", dpi=180)
    plt.close(fig)

    with (out / "summary.txt").open("w", encoding="utf-8") as f:
        f.write("Wafer lot scheduling experiment summary\n")
        f.write(f"Lots={N_JOBS}, stages={N_STAGES}, identical parallel tools/stage={MACHINES_PER_STAGE}\n")
        f.write(f"GA: population={POP_SIZE}, generations={GENERATIONS}, repeats={REPEATS}\n")
        f.write(f"crossover={CROSSOVER_RATE}, mutation={MUTATION_RATE}, elite={ELITE_SIZE}\n\n")
        for name, metrics in baseline_metrics.items():
            f.write(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k,v in metrics.items()) + "\n")
        f.write("GA mean: " + ", ".join(f"{k}={v:.3f}" for k,v in ga_mean.items()) + "\n")
        f.write("GA makespan std: " + f"{ga_std['makespan']:.3f}\n")
        improvement = (baseline_metrics["FIFO"]["makespan"] - ga_mean["makespan"]) / baseline_metrics["FIFO"]["makespan"] * 100
        f.write(f"GA improvement vs FIFO makespan: {improvement:.2f}%\n")
        f.write("\nData are synthetic and generated with fixed seed 2026; this is a simplified flow-shop model, not an industrial fab schedule.\n")

    print("Experiment completed:", out)
    print("Makespan results:")
    for row in rows:
        print(row["algorithm"], round(row["makespan"], 3),
              "std=", round(row["makespan_std"], 3))
    print("GA vs FIFO improvement: %.2f%%" %
          ((baseline_metrics["FIFO"]["makespan"] - ga_mean["makespan"]) /
           baseline_metrics["FIFO"]["makespan"] * 100))


if __name__ == "__main__":
    main()
