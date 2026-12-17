"""Shared building blocks. Imports nothing else from the project.

config/   settings: one dataclass per YAML section, and the loader
schema/   data records the stages pass each other
common/   env, run folders, device
threads/  Stage (a worker thread) and the queues between threads
"""
