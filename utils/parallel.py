"""Default worker counts that respect a Slurm CPU allocation."""
import os


def available_cpus():
    """CPUs this process may use.

    multiprocessing.cpu_count() reports every core on the NODE, not the job's
    --cpus-per-task allocation, so on a cluster it oversubscribes. Prefer, in order:
    SLURM_CPUS_PER_TASK, the CPU affinity mask (Linux; Slurm's cgroup sets it),
    then the machine's core count (macOS has no affinity API).
    """
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit() and int(slurm) > 0:
        return int(slurm)
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def default_workers():
    """Worker processes to use when --workers is not given.

    Inside a Slurm job: the whole allocation (those CPUs are reserved for us).
    Elsewhere: all available CPUs minus 2, leaving headroom on a shared or
    interactive machine (the previous cpu_count - 2 behaviour).
    """
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        return max(1, available_cpus())
    return max(1, available_cpus() - 2)
