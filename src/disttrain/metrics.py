"""CSV field definitions and writer creation."""
import csv


TRAIN_FIELDS = (
    "epoch", "global_step", "loss", "lr", "step_wall_ms", "input_tokens",
    "valid_tokens", "supervised_tokens", "valid_tokens_per_s",
)


def metrics(path, *, append=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists() and path.stat().st_size > 0
    file = path.open("a" if append else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file, fieldnames=TRAIN_FIELDS)
    if not append or not existed:
        writer.writeheader()
    return writer, file
