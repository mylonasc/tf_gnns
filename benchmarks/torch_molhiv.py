"""Matched two-layer GCN on preloaded OGBG-MOLHIV batches, with Adam."""

import argparse
import gzip
from pathlib import Path

import keras
import numpy as np
import torch
from torch_geometric.nn import GCNConv, global_mean_pool

from benchmarks.torch_components import measure
from tf_gnns.models.gcn import SparseGCN


def load(raw, count, device):
    def read(field, rows):
        with gzip.open(raw / f"{field}.csv.gz") as stream:
            return np.loadtxt(stream, delimiter=",", max_rows=rows, ndmin=2)

    sizes = read("num-node-list", count).astype(np.int64).ravel()
    edges = read("num-edge-list", count).astype(np.int64).ravel()
    index = read("edge", edges.sum()).astype(np.int64)
    index += np.repeat(sizes.cumsum() - sizes, edges)[:, None]
    # Raw MOLHIV lists each bond once. OGB adds reverse edges when loading.
    index = np.concatenate((index, index[:, ::-1]), axis=0)
    assert not np.any(index[:, 0] == index[:, 1]), "Loop policies differ"
    ids = torch.tensor(np.repeat(np.arange(count), sizes), device=device)
    x = torch.tensor(read("node-feat", sizes.sum()), device=device, dtype=torch.float32)
    y = torch.tensor(read("graph-label", count), device=device, dtype=torch.float32)
    return x, torch.tensor(index.T.copy(), device=device), ids, y


def benchmark(raw, count, steps, device):
    x, index, ids, labels = load(raw, count, device)
    print(f"graphs={count} N={len(x)} E={index.size(1)}")
    graph = dict(nodes=x, senders=index[0], receivers=index[1])
    model = SparseGCN([64, 64], use_root_transform=False, batchnorm=False)
    model(graph)
    ref = torch.nn.ModuleList([GCNConv(x.size(1), 64), GCNConv(64, 64)]).to(device)
    for layer, conv in zip(model.convs, ref):
        layer.kernel.assign(conv.lin.weight.detach().T)
        layer.bias.assign(conv.bias.detach())
    heads = [torch.nn.Linear(64, 1).to(device) for _ in range(2)]
    heads[1].load_state_dict(heads[0].state_dict())

    def forward(i):
        if i == 0:
            h = ref[1](ref[0](x, index).relu(), index)
        else:
            h = model(graph)["nodes"]
        return heads[i](global_mean_pool(h.relu(), ids, size=count))

    torch.testing.assert_close(forward(0), forward(1), atol=1e-5, rtol=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    trials = []
    for i, module in enumerate((ref, model)):
        optimizer = torch.optim.Adam(
            [*module.parameters(), *heads[i].parameters()], lr=1e-3
        )

        def train(i=i, optimizer=optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(forward(i), labels)
            loss.backward()
            optimizer.step()

        train()
        trials.append(train)
    for layer, conv in zip(model.convs, ref):
        torch.testing.assert_close(
            layer.kernel.value.grad, conv.lin.weight.grad.T, atol=1e-5, rtol=1e-4
        )
        torch.testing.assert_close(
            layer.kernel.value, conv.lin.weight.T, atol=1e-5, rtol=1e-4
        )
    torch.testing.assert_close(forward(0), forward(1), atol=2e-5, rtol=2e-4)
    for i, train in enumerate(trials):
        with torch.inference_mode():
            inference = measure(lambda: forward(i), device, steps)
        print(("PyG", "tf_gnns")[i], inference, measure(train, device, steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="OGBG-MOLHIV raw CSV directory")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, "median(IQR) us: inference, train with Adam")
    for count in (1, 64, 512):
        benchmark(args.raw, count, args.steps, device)
