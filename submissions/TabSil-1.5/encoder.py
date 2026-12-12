"""TabSil 1.5 recording encoder. Install tabsil==0.2.5 in the model environment.

CAFE's release extra pins NumPy 2.2.6 and TabSil requires NumPy >=2.3.
For that extra, set TABSIL_PYTHON to a Python with TabSil and cafe-benchmark
installed. Only float32 arrays cross between the two processes.
"""
import io
import os
import subprocess
import sys
from importlib.metadata import version

import cafe
import numpy as np


def _send(stream, array):
    payload = io.BytesIO()
    np.save(payload, array, allow_pickle=False)
    data = payload.getbuffer()
    stream.write(len(data).to_bytes(8, "little"))
    stream.write(data)
    stream.flush()


def _receive(stream):
    size = stream.read(8)
    if not size:
        raise EOFError("TabSil array stream closed")
    return np.load(io.BytesIO(stream.read(int.from_bytes(size, "little"))), allow_pickle=False)


class TabSilEncoder(cafe.Encoder):
    name = "TabSil-1.5"
    max_len = 512
    block = 2

    def __init__(self):
        model_python = os.environ.get("TABSIL_PYTHON")
        self.worker = None
        if model_python and model_python != sys.executable:
            self.worker = subprocess.Popen(
                [model_python, "-u", __file__],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                env={k: v for k, v in os.environ.items() if k != "TABSIL_PYTHON"},
            )
            return

        if version("tabsil") != "0.2.5":
            raise RuntimeError("Install tabsil==0.2.5 to reproduce this encoder.")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        from tabsil.hub import from_pretrained

        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = from_pretrained("aiden-jeon/tabsil-1-5", revision="v1.5", from_hub=True)
        self.model = model.eval().requires_grad_(False).to(self.device)

    def embed(self, x):
        if self.worker is not None:
            _send(self.worker.stdin, x)
            return _receive(self.worker.stdout)

        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        _, channels, length = x.shape
        steps = np.linspace(0, length - 1, min(32, length)).round().astype(np.intp)
        # Bound the memory for the 256 inducing points of every column.
        batch = min(64, max(1, 512 // (channels + 1)))
        features = []
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16), \
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
            for start in range(0, len(x), batch):
                values = np.ascontiguousarray(x[start:start + batch][:, :, steps].transpose(0, 2, 1))
                values = torch.from_numpy(values).to(self.device)
                b, r, c = values.shape
                index = torch.arange(r, device=self.device, dtype=values.dtype).expand(b, r)
                table = torch.cat([values, index.unsqueeze(-1)], dim=-1)
                # TabSil's label-free cell encoding, with all rows of this table as context.
                h = self.model._embed_cells(table, r)
                c, width = h.shape[-2:]
                cls = self.model.cls_tokens.to(h.dtype).expand(b * r, -1, -1)
                n_cls = cls.shape[1]
                for i in range(self.block):
                    column_input = h.transpose(1, 2).reshape(b * c, r, width)
                    h = self.model.column_blocks[i](column_input, r)
                    row_input = h.reshape(b, c, r, width).transpose(1, 2).reshape(b * r, c, width)
                    tokens = self.model.row_blocks[i](torch.cat([cls.to(row_input.dtype), row_input], 1))
                    cls = tokens[:, :n_cls]
                    h = tokens[:, n_cls:].reshape(b, r, c, width)
                features.append(cls.float().reshape(b, r, -1).mean(1).cpu().numpy())
        return np.concatenate(features) if features else np.empty((0, self.model.config.icl_dim), np.float32)


if __name__ == "__main__":
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    encoder = TabSilEncoder()
    while sys.stdin.buffer.peek(1):
        _send(output, encoder.embed(_receive(sys.stdin.buffer)))
