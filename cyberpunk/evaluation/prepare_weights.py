"""Download and verify official backbones before reserving a GPU."""
from pathlib import Path
import hashlib
import torch
from torchvision.models import AlexNet_Weights, VGG19_Weights
import lpips

cache = Path(torch.hub.get_dir()) / "checkpoints"
cache.mkdir(parents=True, exist_ok=True)
for weights in (AlexNet_Weights.IMAGENET1K_V1, VGG19_Weights.IMAGENET1K_V1):
    path = cache / weights.url.rsplit("/", 1)[1]
    print("Preparing", path, flush=True)
    if not path.exists():
        prefix = path.stem.rsplit("-", 1)[1]
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=prefix, progress=False)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    assert h.hexdigest().startswith(path.stem.rsplit("-", 1)[1]), (path, h.hexdigest())
    state = weights.get_state_dict(progress=False, check_hash=True)
    assert len(state) > 10
    print("WEIGHT PASS", path.name, path.stat().st_size, flush=True)
    del state
model = lpips.LPIPS(net="alex").eval()
print("LPIPS PASS", flush=True)
