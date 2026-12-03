"""Dataset auditing and Colab packaging utilities for YOLO datasets."""

from __future__ import annotations

import argparse
import statistics
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import load_yaml, resolve_path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitAudit:
    """Audit metrics and issues for a single dataset split."""

    split: str
    num_images: int = 0
    num_labels: int = 0
    num_boxes: int = 0
    background_images: int = 0
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    corrupt_images: list[str] = field(default_factory=list)
    invalid_label_lines: list[str] = field(default_factory=list)
    box_areas: list[float] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (
            self.missing_labels
            or self.orphan_labels
            or self.corrupt_images
            or self.invalid_label_lines
        )


@dataclass
class DatasetAuditReport:
    """Aggregated audit results across all dataset splits."""

    data_yaml: Path
    nc: int
    names: list[str]
    splits: dict[str, SplitAudit] = field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        return all(s.is_clean for s in self.splits.values())


def _resolve_split_images_dir(yaml_dir: Path, entry: str) -> Path:
    p = Path(entry)
    return p if p.is_absolute() else (yaml_dir / p).resolve()


def _infer_labels_dir(images_dir: Path) -> Path:
    if images_dir.name == "images":
        return images_dir.parent / "labels"
    return images_dir.parent / "labels"


def audit_dataset(
    data_yaml_path: str | Path = "data/merged/data.yaml",
    verify_images: bool = True,
) -> DatasetAuditReport:
    """Validate image/label pairing, image readability, and YOLO box bounds."""
    yaml_path = resolve_path(data_yaml_path)
    cfg = load_yaml(yaml_path)
    yaml_dir = yaml_path.parent

    nc = int(cfg.get("nc", 0))
    names = list(cfg.get("names", []))
    report = DatasetAuditReport(data_yaml=yaml_path, nc=nc, names=names)

    for split_key in ("train", "val", "test"):
        if split_key not in cfg or not cfg[split_key]:
            continue

        img_dir = _resolve_split_images_dir(yaml_dir, str(cfg[split_key]))
        lbl_dir = _infer_labels_dir(img_dir)
        sa = SplitAudit(split=split_key)

        if not img_dir.exists():
            sa.corrupt_images.append(f"Missing images dir: {img_dir}")
            report.splits[split_key] = sa
            continue

        images = {
            p.stem: p
            for p in sorted(img_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        labels = (
            {p.stem: p for p in sorted(lbl_dir.glob("*.txt")) if p.is_file()}
            if lbl_dir.exists()
            else {}
        )

        sa.num_images = len(images)
        sa.num_labels = len(labels)
        sa.missing_labels = sorted(set(images) - set(labels))
        sa.orphan_labels = sorted(set(labels) - set(images))

        for stem, img_path in images.items():
            if verify_images:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    sa.corrupt_images.append(f"{img_path.name}: {exc}")

            lbl_path = labels.get(stem)
            if lbl_path is None:
                continue

            lines = [
                ln.strip()
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not lines:
                sa.background_images += 1
                continue

            for line_no, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) < 5:
                    sa.invalid_label_lines.append(
                        f"{lbl_path.name}:{line_no} too few tokens ({len(parts)})"
                    )
                    continue

                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    sa.invalid_label_lines.append(
                        f"{lbl_path.name}:{line_no} non-numeric values"
                    )
                    continue

                if cls_id < 0 or (nc > 0 and cls_id >= nc):
                    sa.invalid_label_lines.append(
                        f"{lbl_path.name}:{line_no} class_id={cls_id} out of range [0, {nc - 1}]"
                    )
                    continue

                if any(c < 0.0 or c > 1.0 for c in coords):
                    sa.invalid_label_lines.append(
                        f"{lbl_path.name}:{line_no} coordinate outside [0, 1]"
                    )
                    continue

                if len(coords) == 4:
                    _, _, bw, bh = coords
                    if bw <= 0.0 or bh <= 0.0:
                        sa.invalid_label_lines.append(
                            f"{lbl_path.name}:{line_no} non-positive box size ({bw}, {bh})"
                        )
                        continue
                    sa.box_areas.append(bw * bh)

                sa.num_boxes += 1

        report.splits[split_key] = sa

    return report


def format_audit_report(report: DatasetAuditReport) -> str:
    """Format a DatasetAuditReport into a human-readable summary."""
    lines = [
        f"Dataset Audit: {report.data_yaml}",
        f"Classes (nc={report.nc}): {report.names}",
        "-" * 60,
    ]
    total_imgs = 0
    total_boxes = 0

    for split, sa in report.splits.items():
        total_imgs += sa.num_images
        total_boxes += sa.num_boxes
        area_summary = "n/a"
        if sa.box_areas:
            area_summary = (
                f"min={min(sa.box_areas):.4f}, "
                f"median={statistics.median(sa.box_areas):.4f}, "
                f"max={max(sa.box_areas):.4f}"
            )
        lines.append(
            f"[{split}] images={sa.num_images}, labels={sa.num_labels}, "
            f"boxes={sa.num_boxes}, bg={sa.background_images}, "
            f"box_area=({area_summary})"
        )
        if sa.missing_labels:
            lines.append(f"  ! missing_labels ({len(sa.missing_labels)}): {sa.missing_labels[:5]}")
        if sa.orphan_labels:
            lines.append(f"  ! orphan_labels ({len(sa.orphan_labels)}): {sa.orphan_labels[:5]}")
        if sa.corrupt_images:
            lines.append(f"  ! corrupt_images ({len(sa.corrupt_images)}): {sa.corrupt_images[:5]}")
        if sa.invalid_label_lines:
            lines.append(
                f"  ! invalid_label_lines ({len(sa.invalid_label_lines)}): "
                f"{sa.invalid_label_lines[:5]}"
            )

    lines.append("-" * 60)
    lines.append(
        f"Total: {total_imgs} images, {total_boxes} boxes | Status: "
        f"{'CLEAN' if report.is_clean else 'ISSUES FOUND'}"
    )
    return "\n".join(lines)


def package_for_colab(
    dataset_dir: str | Path = "data/merged",
    output_zip: str | Path = "outputs/merged_dataset.zip",
) -> Path:
    """Package `data/merged/` into a zip archive ready for Colab/Kaggle upload."""
    src_dir = resolve_path(dataset_dir)
    if not src_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {src_dir}")

    data_yaml = src_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml inside {src_dir}")

    zip_path = resolve_path(output_zip)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(data_yaml, arcname="data.yaml")
        for split in ("train", "valid", "test"):
            split_dir = src_dir / split
            if not split_dir.exists():
                continue
            for file_path in sorted(split_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(src_dir).as_posix())

    return zip_path


def _main() -> None:
    parser = argparse.ArgumentParser(description="Audit or package the merged YOLO dataset.")
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Validate dataset images and YOLO labels.")
    audit_p.add_argument("--data", default="data/merged/data.yaml", help="Path to data.yaml")
    audit_p.add_argument(
        "--skip-image-verify",
        action="store_true",
        help="Skip opening each image with PIL for faster checks.",
    )

    pkg_p = sub.add_parser("package", help="Zip dataset for Colab/Kaggle GPU training.")
    pkg_p.add_argument("--dataset-dir", default="data/merged", help="Merged dataset directory")
    pkg_p.add_argument(
        "--output", default="outputs/merged_dataset.zip", help="Output zip file path"
    )

    args = parser.parse_args()
    if args.command == "audit":
        report = audit_dataset(args.data, verify_images=not args.skip_image_verify)
        print(format_audit_report(report))
        if not report.is_clean:
            raise SystemExit(1)
    elif args.command == "package":
        out = package_for_colab(args.dataset_dir, args.output)
        size_mb = out.stat().st_size / (1024 * 1024)
        print(f"Packaged dataset to {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    _main()
