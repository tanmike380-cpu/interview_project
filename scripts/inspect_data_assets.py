from industry_agent_lab.data.customer_assets import (
    get_pipe_photo_path,
    load_logistics_order_rows,
    load_pipe_bom_rows,
    load_pipe_photo_observations,
    load_training_material_excerpt,
)


def main() -> None:
    """Print a short summary of the sample customer data."""
    logistics_rows = load_logistics_order_rows()
    pipe_rows = load_pipe_bom_rows()
    pipe_observations = load_pipe_photo_observations()
    pipe_photo_path = get_pipe_photo_path()
    training_excerpt = load_training_material_excerpt()

    print(f"logistics_fields: {len(logistics_rows)}")
    print(f"pipe_bom_rows: {len(pipe_rows)}")
    print(f"pipe_photo_regions: {len(pipe_observations['observations'])}")
    print(f"pipe_photo_file: {pipe_photo_path.name}")
    print(f"training_excerpt_chars: {len(training_excerpt)}")


if __name__ == "__main__":
    main()
