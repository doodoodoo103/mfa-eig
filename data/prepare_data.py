"""Download public data as needed and prepare unstandardized experiment inputs."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig.common import ROOT
import h5py
import numpy as np
from scipy.io import loadmat


EXPECTED = {
    "IndianPines": (10249, 200, 16), "PaviaU": (10000, 103, 9),
    "Salinas": (10000, 204, 16), "Isolet": (1560, 617, 26),
    "Paul15": (2730, 2000, 19), "lung": (203, 3312, 5),
    "TOX_171": (171, 5748, 4), "ALLAML": (72, 7129, 2),
    "Prostate_GE": (102, 5966, 2), "GLIOMA": (50, 4434, 4),
    "HeartCleveland": (297, 13, 2), "Thyroid": (7200, 21, 3),
}
SCENES = {
    "IndianPines": (
        "indian_pines", "6/67/Indian_pines_corrected.mat", "c/c4/Indian_pines_gt.mat",
    ),
    "PaviaU": (
        "pavia", "e/ee/PaviaU.mat", "5/50/PaviaU_gt.mat",
    ),
    "Salinas": (
        "salinas", "a/a3/Salinas_corrected.mat", "f/fa/Salinas_gt.mat",
    ),
}
CHECKSUMS = {
    "Indian_pines_corrected.mat": "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939",
    "Indian_pines_gt.mat": "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c",
    "Isolet.mat": "ea73c69b1342a7def8199458e53a70307a83d557eceb2579863dda57c3ccd2b1",
    "TOX_171.mat": "f52f57e61775b7830c84750456d7fadfd220d1cc8eed26419c3390eb9216cc84",
    "paul15.h5": "6161984f758dd464992edc23f1a8ab89b2081600130c6aa93a1ab12b3ada5bfb",
}
SCIKIT_FEATURE = ("Isolet", "lung", "TOX_171", "ALLAML", "Prostate_GE", "GLIOMA")
THYROID_MEMBERS = ("ann-train.data", "ann-test.data")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(path, urls, expected=None):
    errors = []
    for url in urls:
        temp = None
        try:
            with urlopen(url, timeout=30) as response:
                if "text/html" in response.headers.get("Content-Type", ""):
                    raise ValueError("server returned an HTML page")
                with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    temp = Path(stream.name)
                    shutil.copyfileobj(response, stream)
            if expected is not None:
                actual = digest(temp)
                if actual != expected:
                    raise ValueError(f"expected SHA-256 {expected}, found {actual}")
            temp.replace(path)
            return
        except (URLError, OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    raise OSError(f"Could not download {path.name}\n" + "\n".join(errors))


def raw_file(raw, name, urls, offline, strict):
    path = raw / name
    expected = CHECKSUMS.get(name)
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        download(path, urls, expected=expected if strict else None)
    actual = digest(path)
    print(f"SHA-256 {actual}  {path.name}", flush=True)
    if expected is not None and actual != expected:
        message = f"{name}: expected SHA-256 {expected}, found {actual}"
        if strict:
            raise ValueError(message)
        print(f"Checksum differs from the specification. {message}", file=sys.stderr)
    return path


def save_npz(path, **arrays):
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            np.savez(stream, **arrays)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def only(mat):
    keys = [key for key in mat if not key.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"Expected one MAT array, found {keys}")
    return mat[keys[0]]


def subsample(labels, rs):
    indices = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        count = max(1, int(round(10000 * (len(idx) / len(labels)))))
        indices.extend(rs.permutation(idx)[:count])
    return np.sort(indices)


def read_scene(dataset, raw, offline, strict):
    arrays = []
    mirror, *files = SCENES[dataset]
    for url_path in files:
        name = url_path.rsplit("/", 1)[-1]
        urls = (
            f"https://www.ehu.eus/ccwintco/uploads/{url_path}",
            f"https://huggingface.co/datasets/danaroth/{mirror}/resolve/main/{name}",
        )
        path = raw_file(raw, name, urls, offline, strict)
        arrays.append(only(loadmat(path)))
    X, y = arrays
    if X.shape != (*y.shape, EXPECTED[dataset][1]):
        raise ValueError(f"{dataset}: cannot align cube {X.shape} with labels {y.shape}")
    positive = y > 0
    return X[positive], y[positive]


def uci_tables(raw, archive, members, dataset_id, slug, offline, strict):
    if all((raw / name).is_file() for name in members):
        return [BytesIO(raw_file(raw, name, (), True, strict).read_bytes()) for name in members]
    path = raw_file(raw, archive, (
        f"https://archive.ics.uci.edu/static/public/{dataset_id}/{slug}.zip",
    ), offline, strict)
    with ZipFile(path) as z:
        entries = {Path(entry).name: entry for entry in z.namelist()}
        contents = [z.read(entries[name]) for name in members]
    for name, data in zip(members, contents):
        print(f"SHA-256 {sha256(data).hexdigest()}  {name}", flush=True)
    return [BytesIO(data) for data in contents]


def read_tabular(dataset, raw, offline, strict):
    if dataset in SCIKIT_FEATURE:
        name = f"{dataset}.mat"
        path = raw_file(raw, name, (
            f"https://jundongl.github.io/scikit-feature/files/datasets/{name}",
        ), offline, strict)
        mat = loadmat(path)
        return mat["X"], mat["Y"].ravel()
    if dataset == "HeartCleveland":
        (stream,) = uci_tables(raw, "heart.zip", ("processed.cleveland.data",),
                              45, "heart+disease", offline, strict)
        table = np.genfromtxt(stream, delimiter=",", missing_values="?")
        table = table[~np.isnan(table).any(1)]
        return table[:, :13], table[:, 13] > 0
    files = uci_tables(raw, "thyroid.zip", THYROID_MEMBERS, 102, "thyroid+disease", offline, strict)
    table = np.vstack([np.loadtxt(stream) for stream in files])
    return table[:, :21], table[:, 21]


def read_paul15(raw, offline, strict):
    path = raw_file(raw, "paul15.h5", ("https://falexwolf.de/data/paul15.h5",), offline, strict)
    with h5py.File(path, "r") as h5:
        C = h5["data"][()].T.astype(np.float64)
        y = np.unique(h5["cluster.id"][()][:, 0], return_inverse=True)[1].astype(np.int64)
    n, D, K = EXPECTED["Paul15"]
    if C.ndim != 2 or C.shape[0] != n or C.shape[1] < D or y.shape != (n,) or len(np.unique(y)) != K:
        raise ValueError(f"Paul15: expected {n} cells, at least {D} genes and {K} classes")
    return C, y


def prepare(dataset, raw, processed, scenes, offline, strict):
    if dataset == "Paul15":
        C, y = read_paul15(raw, offline, strict)
        save_npz(processed / "Paul15_raw.npz", C=C, y=y)
        return
    if dataset in scenes:
        X, y = scenes[dataset]
    else:
        X, y = read_tabular(dataset, raw, offline, strict)
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset}: non-finite features")
    X = X[:, np.std(X, axis=0, dtype=np.float64) > 1e-8].astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f"{dataset}: features exceed the float32 range")
    classes, y = np.unique(y, return_inverse=True)
    actual = (*X.shape, len(classes))
    if actual != EXPECTED[dataset]:
        raise ValueError(f"{dataset}: expected (n, D, K) {EXPECTED[dataset]}, got {actual}")
    save_npz(processed / f"{dataset}.npz", X=X, y=y.astype(np.int64))
    print(f"Prepared {dataset} {actual}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="default: all real datasets")
    parser.add_argument("--offline", action="store_true", help="use existing files in data/raw")
    parser.add_argument("--strict-checksums", action="store_true", help="fail on a reference hash mismatch")
    args = parser.parse_args()
    datasets = tuple(dict.fromkeys(args.datasets)) or tuple(EXPECTED)
    for dataset in datasets:
        if dataset not in EXPECTED:
            parser.error(f"unknown dataset {dataset!r}; choose from {', '.join(EXPECTED)}")
    raw, processed = Path(ROOT) / "data/raw", Path(ROOT) / "data/processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    scenes, failures = {}, {}
    rs = np.random.RandomState(0)
    for dataset in SCENES:
        required = dataset in datasets or (dataset == "PaviaU" and "Salinas" in datasets)
        if not required:
            continue
        try:
            X, y = read_scene(dataset, raw, args.offline, args.strict_checksums)
            if dataset != "IndianPines":
                idx = subsample(y, rs)
                X, y = X[idx], y[idx]
            scenes[dataset] = X, y
        except (OSError, ValueError, KeyError) as exc:
            failures[dataset] = exc
            if dataset == "PaviaU" and "Salinas" in datasets:
                failures["Salinas"] = ValueError("PaviaU labels are required for the shared sampling RNG")
                break
    for dataset in datasets:
        if dataset in failures:
            continue
        try:
            prepare(dataset, raw, processed, scenes, args.offline, args.strict_checksums)
        except (OSError, ValueError, KeyError) as exc:
            failures[dataset] = exc
    if failures:
        for dataset, error in failures.items():
            print(f"{dataset}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
