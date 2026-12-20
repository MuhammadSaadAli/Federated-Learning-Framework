"""Downloads MNIST and CIFAR-10 in the raw formats the C++ loader reads."""
import gzip
import io
import tarfile
import urllib.request
from pathlib import Path

DATA = Path("data")
MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
CIFAR = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"

(DATA / "mnist").mkdir(parents=True, exist_ok=True)
for name in ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]:
    print("Downloading", name)
    raw = urllib.request.urlopen(MNIST + name + ".gz").read()
    (DATA / "mnist" / name).write_bytes(gzip.decompress(raw))

print("Downloading CIFAR-10")
blob = urllib.request.urlopen(CIFAR).read()
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
    tar.extractall(DATA)
   
