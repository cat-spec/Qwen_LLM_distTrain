"""Small CPU checks for shared optimizer step and epoch checkpoint semantics."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from src.disttrain.trainer import train_step, signal_train
    from src.disttrain.profiler import my_profiler


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingFlowTest(unittest.TestCase):
    def make_components(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(12, 8)
                self.head = torch.nn.Linear(8, 12)

            def forward(self, input_ids, attention_mask, labels):
                logits = self.head(self.embedding(input_ids))
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, 12), labels[:, 1:].reshape(-1),
                    ignore_index=-100)
                return SimpleNamespace(loss=loss)

        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        batch = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_ids": torch.ones((1, 3), dtype=torch.long),
            "label_ids": torch.tensor([[-100, 2, 3]]),
        }
        return model, optimizer, scheduler, batch

    def test_step_updates_weights_and_counts_tokens(self):
        model, optimizer, scheduler, batch = self.make_components()
        before = model.head.weight.detach().clone()
        result = train_step(model, optimizer, scheduler, batch, torch.device("cpu"))
        self.assertFalse(torch.equal(before, model.head.weight))
        self.assertEqual((result.input_tokens, result.valid_tokens,
                          result.supervised_tokens), (3, 3, 2))
        self.assertEqual(scheduler.last_epoch, 1)

    def test_epoch_checkpoint_and_csv(self):
        model, optimizer, scheduler, batch = self.make_components()
        loader = torch.utils.data.DataLoader([batch], batch_size=None)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with (directory / "steps.csv").open("w", newline="") as file:
                fields = ("epoch", "global_step", "loss", "lr", "step_wall_ms",
                          "input_tokens", "valid_tokens", "supervised_tokens",
                          "valid_tokens_per_s")
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                signal_train(SimpleNamespace(epochs=2, seed=42), model, optimizer,
                             scheduler, loader, writer, directory, torch.device("cpu"),
                             metrics_file=file)
            state = torch.load(directory / "latest.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["epoch"], 1)
            self.assertEqual(len((directory / "steps.csv").read_text().splitlines()), 3)

    def test_profile_exports_cpu_trace(self):
        model, optimizer, scheduler, batch = self.make_components()
        loader = torch.utils.data.DataLoader([batch], batch_size=None)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            my_profiler(model, optimizer, scheduler, loader, output,
                        torch.device("cpu"), wait_steps=1, warmup_steps=1,
                        active_steps=1)
            self.assertTrue((output / "trace.json").is_file())
            self.assertTrue((output / "cpu_ops.txt").is_file())


if __name__ == "__main__":
    unittest.main()
