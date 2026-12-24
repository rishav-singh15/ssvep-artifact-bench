"""Fetching the two public datasets, with a clear way out when the network says no.

Nothing here raises on a network failure. Functions report what is present afterwards, and
`print_upload_instructions` says exactly which files to fetch by hand and where to put them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

from .benchmark import raw_path

log = logging.getLogger(__name__)

ZENODO = "https://zenodo.org/records/14865172/files"
EEGDENOISENET = "https://raw.githubusercontent.com/ncclabsustech/EEGdenoiseNet/master/data"
EDN_FILES: dict[str, int] = {  # expected size in bytes
    "EEG_all_epochs.npy": 18_489_424,
    "EOG_all_epochs.npy": 13_926_480,
    "EMG_all_epochs.npy": 22_929_488,
}
SIDE_FILES: tuple[str, ...] = ("Readme.txt", "Sub_info.txt", "64-channels.loc")

# From the Zenodo record. A truncated .mat file often still loads, just with garbage at the end.
BENCHMARK_MD5: dict[int, str] = {
    1: "281fc8e77da9f1957823624c85b40feb",
    2: "004c1e52b0b2c5607f5b6b347dc8fc2d",
    3: "fb752ad0ad957c3544b4584bc293cfee",
    4: "6dd06df6ffb00d3dcc563c8602d87c3b",
    5: "dd9016d2844698010dec5f5061c5c81a",
    6: "5c1e3401097deba330a2eccedb4a883d",
    7: "fe63a5523576f76e5b5b3e7108cad720",
    8: "c3b945bf6ac866f3b9546fd1138ee268",
    9: "7957d827bbb28f1eb6b918fa0236dc61",
    10: "c61d6d7d99b783618ed8dd2fd54f52d3",
    11: "9d968c6e04b6f82c6e3fbe99235ceefc",
    12: "036678899589c341658ba75bfd845bff",
    13: "b35627676664ae92a0ff7803941fc70b",
    14: "e8733da6dae847d94224bb4ac0fd6484",
    15: "12bcc1dd51a65806e53a08925bbfa715",
    16: "72d5cfe8c2e1f322aa873fdfa662d4f9",
    17: "a872db3268978dc465e6396ea7805abc",
    18: "421ce3e424fb0d152679fbc3c2019e51",
    19: "63c7f37b58c5830455107f1374ccccd5",
    20: "7c50f866da76b184cf8c3a8dd8749b91",
    21: "06d7657e4371650b19ff231a566f9c05",
    22: "e9e530f82842636963982c028c8cdea3",
    23: "cd5d107d9b17004e0d987781f502641a",
    24: "8d1a27bb45baecba380dddded435dfc6",
    25: "3b3f8b02ca96fe96033e016583209dd0",
    26: "958a806714a11cc74c7a4827f7256fe7",
    27: "54948d6d2166706f883a86dd523306fb",
    28: "909c2e5945b6f367a91a098f15874742",
    29: "8a7c994120f1b1ee9cf14f84957ac2bc",
    30: "02b71137aef753cf0a74cbc7637ba7fe",
    31: "ea14e036a6d6267cbb019c25a0f1c16e",
    32: "416b434283bd4ae5bc8581e17503551e",
    33: "24aa136669e9e032a15547c699d82c35",
    34: "f622bc4fea31f7b90df6d6ec8b9a8c62",
    35: "c80b7c72abad0e17ab8eab27d549e316",
}


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, retries: int = 3, timeout: int = 60, expected_min_bytes: int = 1_000) -> bool:
    """Stream `url` to `dest`. Returns False, and leaves nothing behind, if it could not be fetched."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "ssvep-artifact-bench"})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            if part.stat().st_size >= expected_min_bytes:
                part.replace(dest)
                return True
            log.warning("%s: only %d bytes arrived", url, part.stat().st_size)
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            log.warning("%s: attempt %d of %d failed (%s)", url, attempt, retries, err)
            if isinstance(err, urllib.error.HTTPError) and err.code in (401, 403, 404, 407):
                break  # asking again will not change the answer
        part.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(2 * attempt)
    part.unlink(missing_ok=True)
    return False


def _from_zenodo(subject: int, raw_dir: Path) -> bool:
    dest = Path(raw_dir) / f"S{subject}.mat"
    if not download_file(f"{ZENODO}/S{subject}.mat", dest, expected_min_bytes=50_000_000):
        return False
    if _md5(dest) != BENCHMARK_MD5[subject]:
        log.warning("S%d.mat does not match its published checksum; removed", subject)
        dest.unlink()
        return False
    return True


def _from_moabb(subject: int, raw_dir: Path) -> bool:
    """MOABB uses the same mirror, but with its own cache and retry logic. Only tried if it is installed."""
    if importlib.util.find_spec("moabb") is None:
        return False
    try:
        from moabb.datasets import Wang2016

        found = Path(str(Wang2016().data_path(subject)[0]))
        (Path(raw_dir) / f"S{subject}.mat").write_bytes(found.read_bytes())
        return True
    except Exception as err:  # noqa: BLE001 - any failure here just means "try something else"
        log.warning("MOABB could not provide subject %d (%s)", subject, err)
        return False


def download_subject(subject: int, raw_dir: Path) -> bool:
    """Make sure S{subject}.mat is in raw_dir: already there, from Zenodo, or through MOABB."""
    if raw_path(subject, raw_dir) is not None:
        return True
    return _from_zenodo(subject, raw_dir) or _from_moabb(subject, raw_dir)


def download_benchmark(subjects: list[int], raw_dir: Path) -> list[int]:
    """Fetch the given subjects (106 MB each) and return those that are present afterwards.

    The original Tsinghua page is not fetched automatically. It serves archives from behind a page that often
    answers 403, so its address is in the printed instructions instead.
    """
    for name in SIDE_FILES:
        if not (Path(raw_dir) / name).is_file():
            download_file(f"{ZENODO}/{name}", Path(raw_dir) / name)
    return [s for s in subjects if download_subject(s, raw_dir)]


def download_eegdenoisenet(raw_dir: Path) -> bool:
    """Fetch the three artifact arrays (55 MB together)."""
    for name, size in EDN_FILES.items():
        dest = Path(raw_dir) / name
        if dest.is_file() and dest.stat().st_size == size:
            continue
        if not download_file(f"{EEGDENOISENET}/{name}", dest, expected_min_bytes=size):
            return False
    return True


def print_upload_instructions(kind: Literal["benchmark", "eegdenoisenet"]) -> None:
    """What to do by hand when a download is blocked."""
    if kind == "benchmark":
        print(
            "Could not download the Tsinghua SSVEP benchmark. Please download S1.mat … S35.mat (or at least "
            "S1–S10) from https://zenodo.org/records/14865172 and upload them to `data/raw/benchmark/`. The "
            "pipeline will run on whatever subjects are present (minimum 5).\n"
            "The original page is http://bci.med.tsinghua.edu.cn/download.html."
        )
    else:
        print(
            "Could not download EEGdenoiseNet. Please fetch " + ", ".join(EDN_FILES) + " from "
            "https://github.com/ncclabsustech/EEGdenoiseNet (folder data/) and put them in "
            "`data/raw/eegdenoisenet/`. Without them the pipeline falls back to synthetic blinks and muscle "
            "noise, and every result says so."
        )
