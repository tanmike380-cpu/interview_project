import csv
import json
from pathlib import Path


def find_project_root() -> Path:
    """Find the repository root from the current module path."""
    return Path(__file__).resolve().parents[3]


def load_csv_rows(file_path: Path) -> list[dict[str, str]]:
    """Load rows from a UTF-8 CSV file."""
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {file_path}")

    with file_path.open("r", encoding="utf-8", newline="") as file_obj:
        return list(csv.DictReader(file_obj))


def load_text_file(file_path: Path) -> str:
    """Load a UTF-8 text file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Text file does not exist: {file_path}")
    return file_path.read_text(encoding="utf-8")


def load_json_file(file_path: Path) -> dict:
    """Load a UTF-8 JSON file."""
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file does not exist: {file_path}")
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_logistics_order_rows() -> list[dict[str, str]]:
    """Load the sample logistics order rows."""
    data_path = find_project_root() / "data" / "logistics" / "sample_logistics_order.csv"
    return load_csv_rows(data_path)


def load_pipe_bom_rows() -> list[dict[str, str]]:
    """Load the sample pipe BOM rows."""
    data_path = find_project_root() / "data" / "pipe_labeling" / "sample_pipe_bom.csv"
    return load_csv_rows(data_path)


def load_pipe_photo_observations() -> dict:
    """Load rough observations for the customer pipe photo."""
    data_path = find_project_root() / "data" / "pipe_labeling" / "pipe_photo_observations.json"
    return load_json_file(data_path)


def get_pipe_photo_path() -> Path:
    """Get the customer pipe photo path."""
    data_path = find_project_root() / "data" / "pipe_labeling" / "pipe_photo.jpg"
    if not data_path.exists():
        raise FileNotFoundError(f"Pipe photo does not exist: {data_path}")
    return data_path


def load_training_material_excerpt() -> str:
    """Load the sample employee training material excerpt."""
    data_path = find_project_root() / "data" / "employee_training" / "safety_training_excerpt.txt"
    return load_text_file(data_path)
