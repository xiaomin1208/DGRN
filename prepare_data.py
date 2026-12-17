"""Fetch and verify the exact prepared sensor matrices used by DGRN."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import config as cfg

REVISION = "d0940219b73a839f88b0afeaf884ac9fc5e84e5e"
SOURCE = f"https://raw.githubusercontent.com/Alisa668899/SCLIFD_TII/{REVISION}/datasets"
FOLDERS = {"TEP": "origin_data", "MFF": "MFF/origin"}
SHA256 = {
    "TEP": {
        "d00.txt": "4c3c0b11eefacf93e5d2529e2866d7a625e37aa9153d0f95fae17a6c9e560deb",
        "d00_te.txt": "57d56da4199e3d73582855d810be1d13d931386fd728bf1694798c7b0a03678c",
        "d01.txt": "b0da22ac7561d82b0ba0b48bf87d2b3a8655cb23a3dc37330dd03cdd126c387c",
        "d01_te.txt": "e7e6992fb39664e739fccbc001a1c5d5f7cb21829544f734ca3f282c26f680e5",
        "d02.txt": "af1a46ba3a5482be3e7b143606f22ae509138544af2a2d0eb7389459257f8179",
        "d02_te.txt": "a34bd9c3693fa96bd3ee533fb7fbe29a9d226a4e3250b585ef1308e1136dbfb0",
        "d04.txt": "346702fce33d9707f0b4ec5b8f533ccb08be60313607d5156d7e237b80a87b3f",
        "d04_te.txt": "1ccb488dd5feac11aad54623451168abef066229e685872597897800363916f9",
        "d06.txt": "ff0882a44bb74f5d2d1a864425ac7e5ae82420391c7060232cefc08ad5bf7331",
        "d06_te.txt": "8a3adc7121eaa9b9300c27f9c57a8ab356315401cb964310a4a8244dd34bf79d",
        "d07.txt": "e3fd272ed53f899ab0c8278c7eede55418b01a2339b5fcff14a87fefaa3d181d",
        "d07_te.txt": "e01b7c81daf9fccc4495cbde5658296918276b3c078044893f6e945dd91d3446",
        "d08.txt": "4817735e339449bec909d1cbe77e421acc79c7357b8c6b5bb82c6e5788b72449",
        "d08_te.txt": "c0637f02f23b79890b43cfee9604818ad6d7f81532223d76acf1da0d6e2a2cc1",
        "d12.txt": "62fcb3c71c0eda8eaaaf707f35296e60b17baaf9a9aef588687532cf4c560d38",
        "d12_te.txt": "2180fcecb01d1b110b429ba2969d6b18dcc625599e3640e54f69afa32dccbe50",
        "d14.txt": "29fda7d5cae58cb7240e569e2d2d436371d077d282187d9205c7dc01df8755af",
        "d14_te.txt": "e8976d056c0769cebbcec3bcba89d2468040ccae7acbea55ebc3b2e56b217396",
        "d18.txt": "b4d182c070036104cf150bc33f7aa879805f19943eb298bc05bdc8647dc70291",
        "d18_te.txt": "1db5b93a7daa58ed1b641845b58ad818546ced7f3de866c086da18a7ebef5041",
    },
    "MFF": {
        "d00.txt": "33d9bd5ae1c252568d5603459b47cad2cff5bf89a720053cf818a180c99a4006",
        "d00_te.txt": "d826ba7a0125d2f4e6eae19d04210e3132071f7d6712182d7de19eec86a39a36",
        "d01.txt": "888ba3c4b0482e42a155a63eb223975e81190e5ba0f7205174657831f0027534",
        "d01_te.txt": "f3d1fc5463023e3118f0a7d20b358a53c8c233b325a94f3431bd3aeb955c90b6",
        "d02.txt": "640f365b74af4274b4912da3b1293ff253ca7e5106f9db9a6fa4eeab0159f932",
        "d02_te.txt": "c1e0e08d7bb6498cb3845a8306a6c92fa580f8c20296fef0a118e47baaaa45e1",
        "d03.txt": "41eb6f39b8801aa84245b4acb4a8efb037cc8ccd7fb6196235f8deaa6543282a",
        "d03_te.txt": "e740a4a39e4197a8dc5788285826f90578553b430aedca7b7fe7adfb6a86c3f3",
        "d04.txt": "03c143d2cd357ddf5c428192f87fc3e76b7ed40dd4aef12b613db94019319da6",
        "d04_te.txt": "4e356d935525862f204c8c29756ab76af40a7641c132d02b1d465a545b408690",
    },
}


def ensure_file(path, url, digest, download):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Unexpected SHA-256 for {path}. Keep custom inputs separate from the reference data."
            )
        return
    if not download:
        raise FileNotFoundError(f"Missing {path}. Run python prepare_data.py first.")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Incorrect SHA-256 for {url}")
            break
        except (URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def prepare(dataset, root, download=False):
    def check(name):
        ensure_file(
            root / name, f"{SOURCE}/{FOLDERS[dataset]}/{name}", SHA256[dataset][name], download
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, SHA256[dataset]))
    print(f"{dataset}: verified {len(SHA256[dataset])} input files in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=cfg.DATA_DIRS)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for name in [args.dataset] if args.dataset else cfg.DATA_DIRS:
        prepare(name, args.data_root / Path(cfg.DATA_DIRS[name]).name, not args.verify_only)
