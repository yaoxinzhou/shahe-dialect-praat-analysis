from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PITCH_FLOOR_HZ = 75
PITCH_CEILING_HZ = 250
TIME_STEP_SECONDS = 0.01

# First-pass syllable boundaries, checked against the waveform in Praat.
SEGMENTS = {
    "Mandarin": [(0.37, 0.99), (1.24, 1.72), (2.17, 2.49), (3.09, 3.35)],
    "Shahe dialect": [(1.01, 1.38), (2.59, 2.77), (5.61, 5.94), (7.39, 7.64)],
}
SYLLABLES = ["Tone 1", "Tone 2", "Tone 3", "Tone 4"]


def find_praat_executable(requested: Path | None) -> Path:
    if requested is not None:
        if not requested.is_file():
            raise FileNotFoundError(f"Praat executable not found: {requested}")
        return requested

    local_praat = PROJECT.parent / "practice-praat-tones" / "praat" / "Praat.exe"
    if local_praat.is_file():
        return local_praat

    installed_praat = shutil.which("praat") or shutil.which("Praat")
    if installed_praat:
        return Path(installed_praat)
    raise FileNotFoundError(
        "Praat was not found. Install Praat or pass --praat-exe with its full path."
    )


def extract_track(path: Path, praat_exe: Path, temp_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    raw_csv = temp_dir / f"{path.stem}_praat_pitch.csv"
    praat_script = PROJECT / "export_filtered_pitch.praat"
    subprocess.run(
        [
            str(praat_exe), "--run", "--FULL-TRUST", "--utf8", str(praat_script), str(path), str(raw_csv),
            str(PITCH_FLOOR_HZ), str(PITCH_CEILING_HZ), str(TIME_STEP_SECONDS),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    times: list[float] = []
    frequencies: list[float] = []
    with raw_csv.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            times.append(float(row["time_s"]))
            frequencies.append(float(row["f0_hz"]) if row["f0_hz"] else 0.0)
    return np.asarray(times), np.asarray(frequencies)


def remove_isolated_jumps(values: np.ndarray) -> np.ndarray:
    """Flag isolated F0 jumps >3 semitones from a 7-frame local median."""
    cleaned = values.astype(float, copy=True)
    voiced = np.flatnonzero(cleaned > 0)
    for i in voiced:
        neighbors = [j for j in voiced if abs(j - i) <= 3 and j != i]
        if len(neighbors) < 3:
            continue
        local_median = float(np.median(cleaned[neighbors]))
        distance_st = abs(12 * np.log2(cleaned[i] / local_median))
        if distance_st > 3:
            cleaned[i] = np.nan
    cleaned[cleaned == 0] = np.nan
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare four-syllable F0 contours.")
    parser.add_argument("mandarin_wav", type=Path)
    parser.add_argument("dialect_wav", type=Path)
    parser.add_argument("--praat-exe", type=Path, help="Praat executable; auto-detected if omitted")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    praat_exe = find_praat_executable(args.praat_exe)

    with tempfile.TemporaryDirectory(prefix="praat-f0-") as temp_directory:
        temp_dir = Path(temp_directory)
        tracks = {
            "Mandarin": extract_track(args.mandarin_wav, praat_exe, temp_dir),
            "Shahe dialect": extract_track(args.dialect_wav, praat_exe, temp_dir),
        }
    plot_data: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    csv_rows: list[list[object]] = []

    for label, (times, f0) in tracks.items():
        plot_data[label] = []
        for syllable, (start, end) in zip(SYLLABLES, SEGMENTS[label]):
            mask = (times >= start) & (times <= end)
            segment_times = times[mask]
            raw = f0[mask]
            cleaned = remove_isolated_jumps(raw)
            edge_frames = max(2, int(round(len(cleaned) * 0.10)))
            cleaned[:edge_frames] = np.nan
            cleaned[-edge_frames:] = np.nan
            relative = (segment_times - start) / (end - start) * 100
            plot_data[label].append((relative, cleaned))
            for t, rel_t, extracted_f0, clean_f0 in zip(segment_times, relative, raw, cleaned):
                csv_rows.append(
                    [label, syllable, f"{start:.2f}", f"{end:.2f}", f"{t:.3f}",
                     f"{rel_t:.1f}", f"{extracted_f0:.2f}" if extracted_f0 > 0 else "",
                     f"{clean_f0:.2f}" if np.isfinite(clean_f0) else ""]
                )

    csv_path = args.output_dir / "four_syllable_f0_frames.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow([
            "variety", "syllable_label", "segment_start_s", "segment_end_s",
            "time_s", "relative_time_percent", "extracted_f0_hz", "cleaned_f0_hz",
        ])
        writer.writerows(csv_rows)

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
    colors = ["#2878B5", "#F28E2B", "#59A14F", "#B54444"]
    for axis, label in zip(axes, ["Mandarin", "Shahe dialect"]):
        for syllable, color, (relative, cleaned) in zip(
            SYLLABLES, colors, plot_data[label]
        ):
            axis.plot(relative, cleaned, marker=".", markersize=3, linewidth=1.4,
                      color=color, label=syllable)
        axis.set_title(label)
        axis.set_ylabel("F0 (Hz)")
        axis.set_ylim(75, 250)
        axis.set_yticks(np.arange(75, 251, 25))
        axis.tick_params(axis="y", labelleft=True)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right", ncol=4, frameon=True)
    axes[-1].set_xlabel("Relative time within syllable (%)")
    figure.suptitle("Mandarin and Shahe dialect: four tone syllables (one token each)")
    figure.tight_layout(rect=(0.02, 0.02, 1, 0.95))
    png_path = args.output_dir / "four_syllable_f0_comparison.png"
    figure.savefig(png_path, dpi=180)
    print(f"Wrote {png_path}")
    print(f"Wrote {csv_path}")
    print("Method: Praat filtered autocorrelation; pitch range: 75–250 Hz; time step: 0.01 s.")
    print("The plot omits each token's outer 10% and isolated jumps >3 semitones.")


if __name__ == "__main__":
    main()

