"""npusim: tiling-aware latency model for CPU-style NPUs, driven by GenZ model shapes.

Hardware (hardware/*.json), workload (workloads/*.json) and mapper are independent.
"""
from .hardware import Hardware
from .mapper import best_mapping, plan, simulate
from .workload import load_workload
