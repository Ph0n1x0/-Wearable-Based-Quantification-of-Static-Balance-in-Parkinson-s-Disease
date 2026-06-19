from __future__ import annotations

from pathlib import Path

import pandas as pd


def convert_csv_tree_to_parquet(root_dir: Path) -> tuple[int, int]:
	"""Convert all CSV files under root_dir to Parquet and remove the CSV files."""
	converted = 0
	failed = 0

	for csv_path in root_dir.rglob("*.csv"):
		parquet_path = csv_path.with_suffix(".parquet")
		try:
			df = pd.read_csv(csv_path)
			df.to_parquet(parquet_path, index=False)
			csv_path.unlink()
			converted += 1
			print(f"Converted and removed: {csv_path}")
		except Exception as exc:  # pylint: disable=broad-except
			failed += 1
			print(f"Failed: {csv_path} -> {exc}")

	return converted, failed


def main() -> None:
	script_dir = Path(__file__).resolve().parent
	converted, failed = convert_csv_tree_to_parquet(script_dir)
	print(f"Done. Converted: {converted}, Failed: {failed}")


if __name__ == "__main__":
	main()
