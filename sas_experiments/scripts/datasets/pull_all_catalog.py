#!/usr/bin/env python3
"""Unified catalog & retrieval CLI for all 16 public/gated Sonar & SAS datasets.

Covers both the 3 primary experimental datasets (SASSED, SCTD, ApertureLab SAS v1.1)
and 13 additional SAS, Side-Scan Sonar (SSS), Forward-Looking Sonar (FLS), and
Sonar-Language datasets documented in `sas_experiments/docs/DATASETS.md`.

Environment variables:
    HF_TOKEN: Used automatically for Hugging Face downloads (required for gated repos
              like `deeprealaiml/SeafloorAI` and `Dinoman1221/sonarvision-multisource-v6`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Dict, List, Optional
import zlib

import requests
from tqdm import tqdm


@dataclass
class DatasetSpec:
    key: str
    name: str
    modality: str
    real_or_sim: str
    source_type: str  # mendeley | github_file | hf_dataset | figshare | zenodo | git_repo | external_script
    identifier: str
    url: str
    gated: bool = False
    approx_size: str = "varies"
    description: str = ""
    extra: Dict[str, str] = field(default_factory=dict)


CATALOG: Dict[str, DatasetSpec] = {
    "sassed": DatasetSpec(
        key="sassed",
        name="SASSED (Synthetic Aperture Sonar Seabed Environment Dataset, V4)",
        modality="High-Frequency SAS (Complex HDF5)",
        real_or_sim="Real (NSWC Panama City Division)",
        source_type="external_script",
        identifier="10.17632/s5j5gzr2vc.4",
        url="https://data.mendeley.com/datasets/s5j5gzr2vc/4",
        approx_size="1.11 GB (sassed.h5)",
        description="129 real complex-valued 1001x1001 SAS snippets with hand-segmented seabed texture masks.",
        extra={"script": "pull_sassed.py"},
    ),
    "sctd": DatasetSpec(
        key="sctd",
        name="SCTD 1.0 (Sonar Common Target Detection Dataset)",
        modality="InSAS + SSS + FLS",
        real_or_sim="Real (Field Surveys)",
        source_type="external_script",
        identifier="MingqiangNing/SCTD",
        url="https://github.com/MingqiangNing/SCTD",
        approx_size="79.3 MB (SCTD.zip)",
        description="497 high-res field sonar images with 596 bounding boxes across ship, aircraft, and human.",
        extra={"script": "pull_sctd.py"},
    ),
    "aperturelab_sas_v1_1": DatasetSpec(
        key="aperturelab_sas_v1_1",
        name="ApertureLab Synthetic Aperture Sonar Dataset v1.1",
        modality="Stripmap TDBP SAS (2.5 cm/px)",
        real_or_sim="Physics Simulation (ApertureLab)",
        source_type="external_script",
        identifier="idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1",
        url="https://huggingface.co/datasets/idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1_1",
        approx_size="~22 MB/swath (1,000 swaths total)",
        description="Georeferenced SAS swaths with separate target highlight and acoustic shadow COCO polygons.",
        extra={"script": "pull_aperturelab_sas.py"},
    ),
    "aperturelab_sas_v1": DatasetSpec(
        key="aperturelab_sas_v1",
        name="ApertureLab Synthetic Aperture Sonar Dataset v1.0",
        modality="Stripmap TDBP SAS",
        real_or_sim="Physics Simulation",
        source_type="hf_dataset",
        identifier="idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1",
        url="https://huggingface.co/datasets/idg101/Aperture_Lab_Synthetic_Aperture_Sonar_v1",
        approx_size="~20 GB full (selective fetch supported)",
        description="Initial v1.0 release of ApertureLab simulated SAS scenes and COCO labels.",
    ),
    "aperturelab_sss_v1": DatasetSpec(
        key="aperturelab_sss_v1",
        name="ApertureLab Synthetic Side-Scan Sonar Dataset v1",
        modality="Side-Scan Sonar (SSS)",
        real_or_sim="Physics Simulation",
        source_type="hf_dataset",
        identifier="idg101/Aperture_Lab_Synthetic_Side_Scan_Sonar_v1",
        url="https://huggingface.co/datasets/idg101/Aperture_Lab_Synthetic_Side_Scan_Sonar_v1",
        approx_size="~15 GB full (selective fetch supported)",
        description="Physics-simulated side-scan sonar swaths with target and shadow annotations.",
    ),
    "airsas": DatasetSpec(
        key="airsas",
        name="AirSAS (In-Air Synthetic Aperture Sonar Target Scattering)",
        modality="4-Mic Linear Actuator SAS (Complex HDF5 + Raw Echoes)",
        real_or_sim="Real (Controlled Indoor Acoustic Lab, Penn State ARL)",
        source_type="figshare",
        identifier="26961892",
        url="https://springernature.figshare.com/articles/dataset/An_in-air_synthetic_aperture_sonar_dataset_of_target_scattering_in_environments_of_varying_complexity/26961892",
        approx_size="85.8 GB full zip (supports HTTP-Range single .h5 extraction!)",
        description="611 .h5 SAS scenes across 4 targets (solid/hollow sphere, O, Q) and 4 bed/burial complexities.",
        extra={
            "char_zip_url": "https://ndownloader.figshare.com/files/49061617",
            "scenes_zip_url": "https://ndownloader.figshare.com/files/49062316",
        },
    ),
    "seafloor_ai": DatasetSpec(
        key="seafloor_ai",
        name="SeafloorAI / SeafloorGenAI (NeurIPS 2024)",
        modality="Sonar Backscatter + Bathymetry + Geological Captions",
        real_or_sim="Real (62 Geo-distributed Hydrographic Surveys)",
        source_type="hf_dataset",
        identifier="deeprealaiml/SeafloorAI",
        url="https://huggingface.co/datasets/deeprealaiml/SeafloorAI",
        gated=True,
        approx_size="~400 GB full (gated HF repo; preprocessing repo public)",
        description="696K sonar tiles, 827K masks, 696K language descriptions, and 7M QA pairs.",
        extra={"code_repo": "https://github.com/deep-real/SeafloorAI"},
    ),
    "sonarvision_v6": DatasetSpec(
        key="sonarvision_v6",
        name="SonarVision Multisource v6",
        modality="Multi-source Sonar Imagery",
        real_or_sim="Real (Curated Multi-source)",
        source_type="hf_dataset",
        identifier="Dinoman1221/sonarvision-multisource-v6",
        url="https://huggingface.co/datasets/Dinoman1221/sonarvision-multisource-v6",
        gated=True,
        approx_size="varies (manual gate on HF)",
        description="Multi-source curated sonar vision dataset hosted on Hugging Face.",
    ),
    "gavia_sss_mine": DatasetSpec(
        key="gavia_sss_mine",
        name="Teledyne Gavia AUV Side-Scan Sonar Mine Detection",
        modality="AUV Side-Scan Sonar",
        real_or_sim="Real (2010–2021 Field Surveys)",
        source_type="figshare",
        identifier="24574879",
        url="https://figshare.com/articles/dataset/_i_Side-scan_sonar_imaging_for_Mine_detection_i_/24574879",
        approx_size="18–377 MB per survey zip",
        description="AUV side-scan sonar surveys labeled for mine-like object (MLO) detection.",
    ),
    "ocean_instruction": DatasetSpec(
        key="ocean_instruction",
        name="OceanInstruction (Sonar-Open VLM Subset)",
        modality="Multi-Sonar + Bilingual Text Instructions",
        real_or_sim="Real (Curated OceanPile)",
        source_type="hf_dataset",
        identifier="zjunlp/OceanInstruction",
        url="https://huggingface.co/datasets/zjunlp/OceanInstruction",
        approx_size="~2.5 GB",
        description="26,356 sonar image-text instruction pairs for target recognition and VQA.",
    ),
    "seabed_objects_klsg": DatasetSpec(
        key="seabed_objects_klsg",
        name="SeabedObjects-KLSG (Side-Scan Sonar Wrecks & Seafloor)",
        modality="Towed Side-Scan Sonar",
        real_or_sim="Real (L-3 Klein / EdgeTech)",
        source_type="git_repo",
        identifier="https://github.com/Jorwnpay/TGRS_BETL.git",
        url="https://github.com/Jorwnpay/TGRS_BETL",
        approx_size="~95 MB",
        description="385 shipwreck, 62 airplane wreck, and 578 seafloor SSS images bundled in TGRS_BETL.",
    ),
    "sss_seafloor_sediments": DatasetSpec(
        key="sss_seafloor_sediments",
        name="Side-Scan Sonar Seafloor Sediments & Benthic SSL Dataset",
        modality="Side-Scan Sonar",
        real_or_sim="Real (Field Surveys, Rajani et al. 2023)",
        source_type="zenodo",
        identifier="10209445",
        url="https://zenodo.org/records/10209445",
        approx_size="~49.8 GB split zip",
        description="Fine-grained side-scan sonar semantic segmentation and self-supervised pretraining tiles.",
    ),
    "subpipe": DatasetSpec(
        key="subpipe",
        name="SubPipe (Submarine Pipeline Inspection SSS + RGB)",
        modality="Side-Scan Sonar + Optical RGB + Navigation",
        real_or_sim="Real (OCEANS 2024)",
        source_type="zenodo",
        identifier="12666132",
        url="https://zenodo.org/records/12666132",
        approx_size="4.7 GB (SubPipeMini2 SSS subset) / 26.7 GB full",
        description="Annotated SSS pipeline bounding boxes, RGB masks, and AUV pose trajectories.",
    ),
    "uxo_acoustic_optical": DatasetSpec(
        key="uxo_acoustic_optical",
        name="UXO Acoustic-Optical Perception Dataset",
        modality="ARIS 3000 FLS + GoPro RGB",
        real_or_sim="Real (DFKI OCEANS 2024)",
        source_type="zenodo",
        identifier="13778485",
        url="https://zenodo.org/records/13778485",
        approx_size="varies by trajectory archive",
        description="74,000+ frames across ~100 trajectories of 3 UXO targets with cross-modal calibration.",
    ),
    "sovis": DatasetSpec(
        key="sovis",
        name="SOVIS (Synchronized Optical-Sonar Trondheimfjord Dives)",
        modality="Oculus M750d FLS + Blueye X3 RGB",
        real_or_sim="Real (17 Field Dives)",
        source_type="hf_dataset",
        identifier="weitung1121/SOVIS",
        url="https://huggingface.co/datasets/weitung1121/SOVIS",
        approx_size="varies (selective shard download)",
        description="69,481 matched sonar-camera pairs, 106K raw pings, and 306 sonar bounding boxes.",
    ),
    "ai4shipwrecks": DatasetSpec(
        key="ai4shipwrecks",
        name="AI4Shipwrecks (Thunder Bay AUV Side-Scan Sonar)",
        modality="AUV Side-Scan Sonar",
        real_or_sim="Real (IJRR 2025, UM Field Robotics)",
        source_type="git_repo",
        identifier="https://github.com/umfieldrobotics/ai4shipwrecks-scripts.git",
        url="https://umfieldrobotics.github.io/ai4shipwrecks/",
        approx_size="loader scripts + site-split SSS imagery",
        description="AUV side-scan sonar shipwreck and debris binary segmentation benchmark.",
    ),
}


def stream_download(url: str, dest: Path, headers: Optional[Dict[str, str]] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size / 1048576:.2f} MB)")
        return dest
    with requests.get(url, stream=True, allow_redirects=True, headers=headers, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp.rename(dest)
    return dest


def fetch_remote_zip_entries_via_range(zip_url: str, out_dir: Path, max_files: int = 5) -> List[Path]:
    """Extract individual `.h5` files from a giant remote ZIP (e.g., 86 GB AirSAS) via HTTP Range!"""
    r0 = requests.get(zip_url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
    r0.raise_for_status()
    resolved_url = r0.url
    cr = r0.headers.get("Content-Range", "")
    size = int(cr.split("/")[-1]) if "/" in cr else int(r0.headers["Content-Length"])

    # Fetch last 65 KB for End of Central Directory (EOCD / ZIP64 EOCD)
    tail_len = min(size, 131072)
    r = requests.get(zip_url, allow_redirects=True, headers={"Range": f"bytes={size - tail_len}-{size - 1}"}, timeout=60)
    r.raise_for_status()
    tail = r.content

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError("Could not locate ZIP EOCD record via HTTP Range.")

    # Check ZIP64 EOCD locator right before EOCD (20 bytes)
    cd_offset = None
    cd_size = None
    if eocd_pos >= 20 and tail[eocd_pos - 20 : eocd_pos - 16] == b"PK\x06\x07":
        (_, z64_eocd_offset, _) = struct.unpack("<IQI", tail[eocd_pos - 16 : eocd_pos])
        r64 = requests.get(
            zip_url,
        allow_redirects=True,
            headers={"Range": f"bytes={z64_eocd_offset}-{z64_eocd_offset + 55}"},
            timeout=60,
        )
        r64.raise_for_status()
        b64 = r64.content
        if b64[:4] == b"PK\x06\x06":
            cd_size, cd_offset = struct.unpack("<QQ", b64[40:56])

    if cd_offset is None:
        _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22])

    print(f"[airsas-range] Reading Central Directory ({cd_size / 1024:.1f} KB) from 86 GB archive...")
    rcd = requests.get(
        zip_url,
        allow_redirects=True,
        headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"},
        timeout=60,
    )
    rcd.raise_for_status()
    cd_buf = rcd.content

    entries = []
    pos = 0
    while pos + 46 <= len(cd_buf) and cd_buf[pos : pos + 4] == b"PK\x01\x02":
        (
            _,
            _,
            _,
            _,
            method,
            _,
            _,
            _,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _,
            _,
            _,
            local_hdr_off,
        ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_buf[pos : pos + 46])
        fname = cd_buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", "replace")
        extra = cd_buf[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
        # Parse ZIP64 extra field (0x0001) if 32-bit fields overflowed
        ep = 0
        while ep + 4 <= len(extra):
            header_id, data_sz = struct.unpack("<HH", extra[ep : ep + 4])
            if header_id == 0x0001:
                zdata = extra[ep + 4 : ep + 4 + data_sz]
                zp = 0
                if uncomp_size == 0xFFFFFFFF and zp + 8 <= len(zdata):
                    uncomp_size = struct.unpack("<Q", zdata[zp : zp + 8])[0]
                    zp += 8
                if comp_size == 0xFFFFFFFF and zp + 8 <= len(zdata):
                    comp_size = struct.unpack("<Q", zdata[zp : zp + 8])[0]
                    zp += 8
                if local_hdr_off == 0xFFFFFFFF and zp + 8 <= len(zdata):
                    local_hdr_off = struct.unpack("<Q", zdata[zp : zp + 8])[0]
            ep += 4 + data_sz
        if fname.endswith(".h5"):
            entries.append((fname, method, comp_size, uncomp_size, local_hdr_off))
        pos += 46 + fname_len + extra_len + comment_len

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fname, method, comp_size, uncomp_size, lhoff in entries[:max_files]:
        rlh = requests.get(zip_url, allow_redirects=True, headers={"Range": f"bytes={lhoff}-{lhoff + 29}"}, timeout=30)
        rlh.raise_for_status()
        _, _, _, _, _, _, _, _, _, l_fn_len, l_ex_len = struct.unpack("<4sHHHHHIIIHH", rlh.content)
        data_start = lhoff + 30 + l_fn_len + l_ex_len
        data_end = data_start + comp_size - 1
        dest = out_dir / Path(fname).name
        if dest.exists():
            saved.append(dest)
            continue
        print(f"[airsas-range] Pulling {fname} ({comp_size / 1048576:.1f} MB compressed)...")
        rdata = requests.get(zip_url, allow_redirects=True, headers={"Range": f"bytes={data_start}-{data_end}"}, timeout=120)
        rdata.raise_for_status()
        raw = rdata.content
        if method == 0:
            payload = raw
        elif method == 8:
            payload = zlib.decompress(raw, -zlib.MAX_WBITS)
        else:
            raise RuntimeError(f"Unsupported zip compression method {method}")
        dest.write_bytes(payload)
        saved.append(dest)
    return saved


def check_remote_status(spec: DatasetSpec, hf_token: Optional[str]) -> Dict[str, object]:
    headers = {}
    if spec.source_type == "hf_dataset" and hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    probe_url = spec.url
    if spec.source_type == "hf_dataset":
        probe_url = f"https://huggingface.co/api/datasets/{spec.identifier}"
    elif spec.source_type == "figshare":
        probe_url = f"https://api.figshare.com/v2/articles/{spec.identifier}"
    elif spec.source_type == "zenodo":
        probe_url = f"https://zenodo.org/api/records/{spec.identifier}"
    try:
        r = requests.get(probe_url, headers=headers, stream=True, timeout=15)
        code = r.status_code
        r.close()
        return {"dataset": spec.key, "http_status": code, "reachable": code in (200, 401, 403), "authorized": code == 200}
    except Exception as exc:
        return {"dataset": spec.key, "http_status": None, "reachable": False, "error": str(exc)}


def pull_dataset(
    key: str,
    base_dir: Path,
    max_items: int = 10,
    subset: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> None:
    if key not in CATALOG:
        raise SystemExit(f"Unknown dataset '{key}'. Choices: {', '.join(CATALOG)}")
    spec = CATALOG[key]
    target_dir = base_dir / key
    target_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = Path(__file__).resolve().parent

    if spec.source_type == "external_script":
        script_path = scripts_dir / spec.extra["script"]
        cmd = [sys.executable, str(script_path), "--out-dir", str(target_dir)]
        if key == "aperturelab_sas_v1_1":
            cmd += ["--max-scenes", str(max_items)]
        subprocess.run(cmd, check=True)
        return

    if spec.source_type == "hf_dataset":
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi(token=hf_token)
        info = api.dataset_info(spec.identifier)
        all_files = [s.rfilename for s in (info.siblings or [])]
        selected = all_files[: max(5, max_items)]
        print(f"[hf] Downloading {len(selected)}/{len(all_files)} files from {spec.identifier}...")
        snapshot_download(
            repo_id=spec.identifier,
            repo_type="dataset",
            local_dir=str(target_dir),
            allow_patterns=selected,
            token=hf_token,
        )
        return

    if spec.source_type == "figshare":
        if key == "airsas":
            stream_download(spec.extra["char_zip_url"], target_dir / "characterization_data.zip")
            fetch_remote_zip_entries_via_range(
                spec.extra["scenes_zip_url"], target_dir / "scenes", max_files=max_items
            )
            return
        meta = requests.get(f"https://api.figshare.com/v2/articles/{spec.identifier}", timeout=30).json()
        files = meta.get("files", [])
        if subset:
            files = [f for f in files if subset.lower() in f["name"].lower()]
        for fmeta in files[:max_items]:
            stream_download(fmeta["download_url"], target_dir / fmeta["name"])
        return

    if spec.source_type == "zenodo":
        meta = requests.get(f"https://zenodo.org/api/records/{spec.identifier}", timeout=30).json()
        files = meta.get("files", [])
        if subset:
            files = [f for f in files if subset.lower() in f["key"].lower()]
        for fmeta in files[:max_items]:
            dl_url = fmeta["links"]["self"]
            stream_download(dl_url, target_dir / fmeta["key"])
        return

    if spec.source_type == "git_repo":
        repo_dest = target_dir / "repo"
        if not repo_dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", spec.identifier, str(repo_dest)], check=True)
        else:
            print(f"[skip] {repo_dest} already cloned")
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List all 16 cataloged sonar/SAS datasets")
    parser.add_argument("--check-remote", action="store_true", help="Verify HTTP/HF reachability & gate status")
    parser.add_argument("--dataset", type=str, help="Dataset key to pull (or 'benchmark_suite' for SASSED+SCTD+ApertureLab)")
    parser.add_argument("--out-root", type=Path, default=Path("sas_experiments/data"))
    parser.add_argument("--max-scenes", "--max-samples", dest="max_items", type=int, default=10)
    parser.add_argument("--subset", type=str, default=None, help="Optional filename filter for Figshare/Zenodo")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")

    if args.list:
        for k, spec in CATALOG.items():
            gate_tag = " [GATED - needs HF_TOKEN approval]" if spec.gated else ""
            print(f"- {k:24s} | {spec.modality:38s} | {spec.approx_size}{gate_tag}\n    {spec.url}")

    if args.check_remote:
        results = [check_remote_status(spec, hf_token) for spec in CATALOG.values()]
        print(json.dumps(results, indent=2))

    if args.dataset:
        if args.dataset == "benchmark_suite":
            for ds in ("sassed", "sctd", "aperturelab_sas_v1_1"):
                pull_dataset(ds, args.out_root, max_items=args.max_items, hf_token=hf_token)
        else:
            pull_dataset(args.dataset, args.out_root, max_items=args.max_items, subset=args.subset, hf_token=hf_token)


if __name__ == "__main__":
    main()
