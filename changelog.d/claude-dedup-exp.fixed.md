`experiments/result_folders.finished` treats a checkpoint too large for a float, such as `10**400` in JSON, as invalid, so the run counts as unfinished. It raised `OverflowError` before.
